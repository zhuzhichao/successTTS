# -*- coding: utf-8 -*-
"""IndexTTS 2.0 前端注音与术语表增强适配层（集成至 successTTS）。

核心能力：
1. 统一注音 ``<word|reading>`` 2.0 编译层（在 ``TextNormalizer.normalize()`` 之后、
   ``tokenize_by_CJK_char`` 之前运行）：
   - 合法中文拼音（经 ``jqx + u/ü -> v`` 规范化并全部命中 ``pinyin.vocab`` 1,728 项）
     编译为前后带空格的裸大写拼音 token；
   - 空格拆解字母或中文谐音直接输出右侧文本，绝不输出连字符 ``-``；
   - 误传入 2.5 CMU/ARPAbet 音标时识别并告警降级，绝不让 ``<|>/0-9`` 产生 ``<unk>``。
2. 词边界与大小写敏感的术语表替换 ``apply_glossary_safe()``：
   - 对 ASCII 术语加拉丁词边界，全大写缩写严格区分大小写；
   - 支持白名单不拆词（如 ``BOSS``, ``OK``, ``APP``, ``CPU``）；
   - 跳过 ``<word|reading>`` 标注内部。
3. 兼容处理 ``PINYIN_TONE_PATTERN`` 与 ``A1``/``E4`` 等编号冲突。
4. 提供完整 2.0 前端适配器 ``V2FrontendAdapter`` 与不劈开拆解缩写的 ``split_segments_safe()``。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import yaml

logger = logging.getLogger(__name__)

def _default_model_dir() -> str:
    return (
        os.environ.get("SUCCESSTTS_MODEL_DIR")
        or os.environ.get("INDEXTTS_MODEL_DIR")
        or "checkpoints"
    )


DEFAULT_PINYIN_VOCAB_PATH = os.environ.get(
    "SUCCESSTTS_PINYIN_VOCAB_PATH",
    os.path.join(_default_model_dir(), "pinyin.vocab"),
)
DEFAULT_BPE_MODEL_PATH = os.environ.get(
    "SUCCESSTTS_BPE_MODEL_PATH",
    os.path.join(_default_model_dir(), "bpe.model"),
)

PRON_ANNOTATION_PATTERN = re.compile(r"<([^|>\n]+)\|([^>\n]+)>")

# jqx + u/ü -> v 纠偏（不误伤 jiu/qiu/xiu，因为声母后紧跟 u/ü）
_JQX_U_TO_V_PATTERN = re.compile(r"^([jqx])[uü](n|e|an)?([1-5])$", re.IGNORECASE)
# lü/nü -> lv/nv
_LN_U_TO_V_PATTERN = re.compile(r"^([ln])[ü](e)?([1-5])$", re.IGNORECASE)

# 2.5 CMU / ARPAbet 音素集合（用于检测误传入 2.5 音标）
_CMU_VOWELS = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY",
    "IH", "IY",
    "OW", "OY",
    "UH", "UW",
})
_CMU_CONSONANTS = frozenset({
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L",
    "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V",
    "W", "Y", "Z", "ZH",
})
_CMU_STRESSED_VOWEL_RE = re.compile(r"^(AA|AE|AH|AO|AW|AY|EH|ER|EY|IH|IY|OW|OY|UH|UW)[012]$")
_CMU_DISTINCTIVE_CONSONANTS = frozenset({"DH", "HH", "JH", "NG", "SH", "TH", "ZH", "CH"})

# 与 PINYIN_TONE_PATTERN 冲突的单大写字母+声调数字编号（pinyin.vocab 中仅 A/E/O 存在单字母拼音）
_CODE_PINYIN_CONFLICT_RE = re.compile(r"(?<![A-Za-z0-9])([AEO])([1-5])(?![A-Za-z0-9])")
_DIGIT_ZH = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五"}
_DIGIT_EN = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five"}

# 残余未覆盖缩写与字母数字代号检测（在术语表与注音编译完成后运行）
DEFAULT_RESIDUAL_WHITELIST: FrozenSet[str] = frozenset({
    "BOSS", "OK", "APP", "CPU", "GPU", "GPS", "DNA", "RPG", "ATM", "DJ", "VIP",
})
_RESIDUAL_ASCII_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?![A-Za-z0-9])")
_RESIDUAL_UPPER_RE = re.compile(r"[A-Z]{2,}")
_RESIDUAL_ALNUM_CODE_RE = re.compile(r"[A-Za-z]+\d+|\d+[A-Za-z]+")
_DEFAULT_COMMON_GLOSSARY_PATH = Path(__file__).resolve().parent / "glossary_common.yaml"

# Targeted full-width ASCII alphanumeric table (０-９, Ａ-Ｚ, ａ-ｚ -> ASCII).
# Deliberately leaves Chinese/Unicode punctuation (……, —, ！, ？, ，) untouched.
_FULLWIDTH_ALNUM_TRANS = str.maketrans(
    {
        **{cp: cp - 0xFEE0 for cp in range(0xFF10, 0xFF1A)},
        **{cp: cp - 0xFEE0 for cp in range(0xFF21, 0xFF3B)},
        **{cp: cp - 0xFEE0 for cp in range(0xFF41, 0xFF5B)},
    }
)


def _normalize_fullwidth_alnum(text: str) -> str:
    """将全角 ASCII 字母与数字（０-９、Ａ-Ｚ、ａ-ｚ）归一化为半角，保留中文标点（如 ``……``、``—``、``！``、``？``、``，``）。"""
    return text.translate(_FULLWIDTH_ALNUM_TRANS)


def load_pinyin_vocab(vocab_path: str = DEFAULT_PINYIN_VOCAB_PATH) -> Set[str]:
    """加载 checkpoints/pinyin.vocab（1,728 项），返回大写合法拼音集合。"""
    if not vocab_path or not os.path.exists(vocab_path):
        raise FileNotFoundError(f"pinyin.vocab not found: {vocab_path}")
    vocab: Set[str] = set()
    with open(vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            item = line.strip().upper()
            if item:
                vocab.add(item)
    return vocab


def load_glossary_yaml(yaml_path: str) -> Tuple[Dict[str, Any], Set[str]]:
    """加载 YAML 术语表，返回 (terms_dict, whitelist_set)。

    兼容两种格式：
    - 结构化格式：``{"whitelist": [...], "terms": {...}}``
    - 扁平格式：``{"GTA": "G T A", ...}``
    """
    if not yaml_path or not os.path.exists(yaml_path):
        raise FileNotFoundError(f"glossary yaml not found: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid glossary yaml structure in {yaml_path}")
    if "terms" in data and isinstance(data["terms"], dict):
        terms = dict(data["terms"])
        whitelist = set(data.get("whitelist") or [])
        return terms, whitelist
    return dict(data), set()


def parse_glossary_entry(
    term: str,
    raw_val: Any,
    lang: str = "zh",
) -> Dict[str, Any]:
    """解析单条术语表配置（向后兼容纯字符串与带元数据的字典）。

    支持格式：
    - 纯字符串：``"AI4 FU5 AI4 BI4"``
    - 元数据字典：``{"reading": "...", "verified": True/False, "note": "...", "case_sensitive": True/False}``
    - 双语字典：``{"zh": "...", "en": "...", "case_sensitive": False, "verified": True/False}``
    """
    if isinstance(raw_val, Mapping):
        case_sensitive = bool(raw_val.get("case_sensitive", True))
        verified = bool(raw_val.get("verified", False))
        note = str(raw_val.get("note", "") or "")
        if lang in raw_val and raw_val[lang] is not None:
            reading = str(raw_val[lang])
        elif "reading" in raw_val and raw_val["reading"] is not None:
            reading = str(raw_val["reading"])
        elif "zh" in raw_val and raw_val["zh"] is not None:
            reading = str(raw_val["zh"])
        elif "en" in raw_val and raw_val["en"] is not None:
            reading = str(raw_val["en"])
        else:
            reading = term
        return {
            "reading": reading,
            "verified": verified,
            "case_sensitive": case_sensitive,
            "note": note,
        }
    return {
        "reading": str(raw_val),
        "verified": False,
        "case_sensitive": True,
        "note": "",
    }


def _canonicalize_glossary_value(val: Any) -> Any:
    if isinstance(val, Mapping):
        return {
            str(k): _canonicalize_glossary_value(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, (list, tuple)):
        return [_canonicalize_glossary_value(v) for v in val]
    return val


def compute_glossary_sha256(
    glossary: Mapping[str, Any],
    whitelist: Optional[Iterable[str]] = None,
) -> str:
    """计算合并后生效术语表与白名单的确定性 SHA-256 摘要。"""
    canonical_terms = {
        str(k): _canonicalize_glossary_value(v)
        for k, v in sorted(glossary.items(), key=lambda kv: str(kv[0]))
    }
    canonical_whitelist = sorted({str(w) for w in (whitelist or ())})
    payload = json.dumps(
        {"terms": canonical_terms, "whitelist": canonical_whitelist},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_layered_glossary(
    paths: Sequence[Union[str, Path]],
) -> Tuple[Dict[str, Any], Set[str]]:
    """按顺序加载并合并多层术语表（后加载的游戏叠加层在键冲突时覆盖基础层）。"""
    merged_terms: Dict[str, Any] = {}
    merged_whitelist: Set[str] = set()
    for path in paths:
        terms, wl = load_glossary_yaml(str(path))
        for term in terms:
            if term not in wl:
                merged_whitelist.discard(term)
        merged_terms.update(terms)
        merged_whitelist.update(wl)
    return merged_terms, merged_whitelist


def normalize_pinyin_token(token: str) -> str:
    """规范化单个拼音 token：处理 jqx+u/ü -> v、ln+ü -> v 并转大写。"""
    t = token.strip()
    if not t:
        return ""
    m = _JQX_U_TO_V_PATTERN.match(t)
    if m:
        initial, final, tone = m.group(1), m.group(2) or "", m.group(3)
        return f"{initial}v{final}{tone}".upper()
    m2 = _LN_U_TO_V_PATTERN.match(t)
    if m2:
        initial, final, tone = m2.group(1), m2.group(2) or "", m2.group(3)
        return f"{initial}v{final}{tone}".upper()
    return t.replace("ü", "v").replace("Ü", "V").upper()


def is_cmu_arpabet(reading: str) -> bool:
    """判断读音串是否为 IndexTTS 2.5 的 CMU/ARPAbet 音标（如 ``AY1 . EY1 . EY1``）。"""
    raw_tokens = [tok for tok in re.split(r"\s+", reading.strip()) if tok]
    if not raw_tokens:
        return False

    has_dot_sep = "." in raw_tokens
    phonemes = [tok.upper() for tok in raw_tokens if tok != "."]
    if not phonemes:
        return False

    stressed_vowel_count = 0
    distinctive_cons_count = 0
    for ph in phonemes:
        if _CMU_STRESSED_VOWEL_RE.match(ph):
            stressed_vowel_count += 1
        elif ph in _CMU_CONSONANTS or ph in _CMU_VOWELS:
            if ph in _CMU_DISTINCTIVE_CONSONANTS:
                distinctive_cons_count += 1
        else:
            # 含有非 CMU 符号（如中文字符、非音素单词等）
            return False

    # 至少出现带重音标记的 CMU 元音（0/1/2），或带 '.' 音节分隔且全为 CMU 音素
    if stressed_vowel_count >= 1:
        return True
    if has_dot_sep and (distinctive_cons_count >= 1 or len(phonemes) >= 2):
        return True
    return False


def _sanitize_no_hyphen_text(text: str) -> str:
    """清理文本中的连字符，避免触发 front.py:575 切段插入 200ms 静音。"""
    if "-" not in text:
        return text
    cleaned = re.sub(r"\s*-\s*", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _fallback_from_word(word: str) -> str:
    """当读音非法或为 2.5 CMU 音标时的安全降级策略（绝不输出 <|> 或数字）。"""
    clean_word = word.strip()
    # 纯大写 ASCII 缩写（如 IAA / FBI）降级为空格拆解字母，确保 0 <unk>
    if re.fullmatch(r"[A-Z]{2,}", clean_word):
        return " ".join(clean_word)
    # 清理可能导致 <unk> 的非法尖括号、竖线和连字符
    clean_word = re.sub(r"[<>|]", "", clean_word)
    clean_word = _sanitize_no_hyphen_text(clean_word)
    return clean_word


def compile_pron_annotations(
    text: str,
    pinyin_vocab: Set[str],
    warnings_out: Optional[List[str]] = None,
) -> str:
    """在 ``TextNormalizer.normalize()`` 之后、``tokenize_by_CJK_char`` 之前编译 ``<word|reading>``。

    编译规则：
    1. 中文拼音：``reading`` 按空白切分，经 ``normalize_pinyin_token`` 后全部命中 ``pinyin_vocab``，
       替换为前后带空格的裸大写拼音 token（如 ``银行的<行|HANG2>长`` -> ``银行的 HANG2 长``）。
    2. 2.5 CMU 音标误传入：识别并告警，降级为空格拆解字母或原词，绝不产生 ``<unk>``。
    3. 空格拆解字母或中文谐音（如 ``<FBI|F B I>``、``<IAA|艾 诶 诶>``）：
       直接替换为右侧文本，绝不输出连字符 ``-``。
    4. 其他含数字或非法符号的未命中读音：告警并安全降级，避免 2.0 产生 ``<unk>``。
    """
    if "<" not in text or "|" not in text:
        return text

    def _emit_warning(msg: str) -> None:
        logger.warning(msg)
        if warnings_out is not None:
            warnings_out.append(msg)

    def _replace_match(m: re.Match) -> str:
        word = m.group(1).strip()
        reading = m.group(2).strip()
        if not reading:
            _emit_warning(f"Empty reading in annotation {m.group(0)!r}; falling back to word.")
            return f" {_fallback_from_word(word)} "

        tokens = [tok for tok in re.split(r"\s+", reading) if tok]

        # 1. 检测是否为合法中文拼音（支持多字空格分隔与 jqx+u/ü -> v 规范化）
        norm_pinyin_tokens = [normalize_pinyin_token(tok) for tok in tokens]
        if norm_pinyin_tokens and all(tok in pinyin_vocab for tok in norm_pinyin_tokens):
            return f" {' '.join(norm_pinyin_tokens)} "

        # 2. 检测是否误传入 2.5 的 CMU/ARPAbet 音标
        if is_cmu_arpabet(reading):
            fallback = _fallback_from_word(word)
            _emit_warning(
                f"Detected IndexTTS 2.5 CMU/ARPAbet annotation {m.group(0)!r} in 2.0 pipeline; "
                f"falling back to {fallback!r} to prevent <unk>."
            )
            return f" {fallback} "

        # 3. 检测含未命中数字（如拼错的拼音 QU9 / 重音数字残留）
        if re.search(r"[0-9<>|]", reading):
            fallback = _fallback_from_word(word)
            _emit_warning(
                f"Unsupported numeric/symbol reading in {m.group(0)!r} (not in pinyin.vocab); "
                f"falling back to {fallback!r} to prevent <unk>."
            )
            return f" {fallback} "

        # 4. 空格拆解字母或中文谐音文本：直接替换右侧文本，严禁连字符 '-'
        if "-" in reading:
            sanitized = _sanitize_no_hyphen_text(reading)
            _emit_warning(
                f"Hyphen found in reading {m.group(0)!r}; sanitized to {sanitized!r} "
                f"to avoid front.py:575 forced segmentation."
            )
            return f" {sanitized} "

        return f" {reading} "

    compiled = PRON_ANNOTATION_PATTERN.sub(_replace_match, text)
    # 清理多余空格，保留单个空格分隔
    compiled = re.sub(r"[ \t]{2,}", " ", compiled).strip()
    return compiled


def _protect_annotations(text: str) -> Tuple[str, Dict[str, str]]:
    """临时保护 ``<word|reading>``，防止术语表替换或编号消歧破坏标注内部。"""
    placeholders: Dict[str, str] = {}

    def _repl(m: re.Match) -> str:
        key = f"\x00PRON{len(placeholders)}\x00"
        placeholders[key] = m.group(0)
        return key

    protected = PRON_ANNOTATION_PATTERN.sub(_repl, text)
    return protected, placeholders


def _restore_annotations(text: str, placeholders: Mapping[str, str]) -> str:
    for key, val in placeholders.items():
        text = text.replace(key, val)
    return text


def _build_safe_term_pattern(term: str, case_sensitive: bool = True) -> re.Pattern:
    """为术语构建安全的词边界正则表达式。

    - 首字符为 ASCII 字母/数字：前加 ``(?<![A-Za-z0-9])``
    - 尾字符为 ASCII 字母/数字：后加 ``(?![A-Za-z0-9])``
    - 尾字符为 ``+`` 或 ``#``：后加 ``(?![+#])``（如 ``C++`` 不误伤 ``C+++``，同时匹配 ``C++开发``）
    - 全大写 ASCII 缩写强制区分大小写（禁止 ``re.IGNORECASE``）
    """
    escaped = re.escape(term)
    prefix = r"(?<![A-Za-z0-9])" if term and re.match(r"[A-Za-z0-9]", term[0]) else ""
    if term and re.match(r"[A-Za-z0-9]", term[-1]):
        suffix = r"(?![A-Za-z0-9])"
    elif term and term[-1] in "+#":
        suffix = r"(?![+#])"
    else:
        suffix = ""

    # 全大写缩写强制区分大小写；对不以 S 结尾的纯大写缩写安全支持复数后缀 s（如 NPCs / DJs）
    is_all_upper_ascii = bool(re.fullmatch(r"[A-Z0-9]+", term)) and any(c.isalpha() for c in term)
    allow_plural_s = (
        is_all_upper_ascii
        and len(term) >= 2
        and term[0].isalpha()
        and not term.endswith("S")
    )
    plural_opt = "s?" if allow_plural_s else ""
    flags = 0 if (case_sensitive or is_all_upper_ascii) else re.IGNORECASE
    return re.compile(f"{prefix}{escaped}{plural_opt}{suffix}", flags)


_PINYIN_TOKEN_SHAPE_RE = re.compile(r"^[A-Za-züÜ]+[1-5]$")


def _is_valid_pinyin_token(token: str, pinyin_vocab: Set[str]) -> bool:
    """判断单个 token 是否为命中 pinyin.vocab 的带声调拼音。"""
    if not token or not _PINYIN_TOKEN_SHAPE_RE.match(token):
        return False
    return normalize_pinyin_token(token) in pinyin_vocab


def _wrap_glossary_pinyin_spans(replacement: str, pinyin_vocab: Set[str]) -> str:
    """将术语替换串中的连续合法拼音序列包裹为 ``<__GLOSS_PY__|...>`` 标注。

    这样拼音序列在后续流水线中会受到双重保护：
    1. 不被 ``disambiguate_code_vs_pinyin`` 将 ``A1``/``E4``/``O2`` 误拆为 ``A 一``；
    2. 不被 WeText（zh/en normalizer）将声调数字 ``1-5`` 展开为中文/英文数字，也不受
       ``save_pinyin_tones`` 子串碰撞影响；
    3. 最终在 ``compile_pron_annotations`` 中统一规范化并前后补单空格输出。
    """
    tokens = [tok for tok in re.split(r"\s+", replacement.strip()) if tok]
    if not tokens:
        return replacement
    if not any(_is_valid_pinyin_token(tok, pinyin_vocab) for tok in tokens):
        return replacement

    parts: List[str] = []
    pinyin_buf: List[str] = []

    def _flush_pinyin() -> None:
        if pinyin_buf:
            parts.append(f"<__GLOSS_PY__|{' '.join(pinyin_buf)}>")
            pinyin_buf.clear()

    for tok in tokens:
        if _is_valid_pinyin_token(tok, pinyin_vocab):
            pinyin_buf.append(normalize_pinyin_token(tok))
        else:
            _flush_pinyin()
            parts.append(tok)
    _flush_pinyin()

    # 相邻两个非标注纯 ASCII 片段保留空格；与中文字符/标注拼接时由编译层统一补单空格
    out: List[str] = []
    for idx, part in enumerate(parts):
        if idx > 0:
            prev = parts[idx - 1]
            if not prev.endswith(">") and not part.startswith("<"):
                out.append(" ")
        out.append(part)
    return "".join(out)


def apply_glossary_safe(
    text: str,
    glossary: Mapping[str, Any],
    lang: str = "zh",
    whitelist: Optional[Iterable[str]] = None,
    pinyin_vocab: Optional[Set[str]] = None,
    warnings_out: Optional[List[str]] = None,
    warn_unverified: bool = False,
    verified_outputs_out: Optional[Set[str]] = None,
) -> str:
    """修复词边界与大小写敏感的术语表安全替换函数。

    特性：
    - 保护 ``<word|reading>`` 标注内部不被替换；
    - 支持 ``whitelist``（如 ``BOSS``, ``OK``, ``APP``, ``CPU``）跳过替换；
    - 对 ASCII 术语加拉丁词边界 ``(?<![A-Za-z0-9])...(?![A-Za-z0-9])``；
    - 严格区分大小写（禁止对缩写使用 ``re.IGNORECASE``），防止 ``AI/ID/CD/HP/MP`` 误伤
      ``MAIN/VIDEO/SAID/CHIP``；
    - 安全支持复数全大写缩写（如 ``NPCs``, ``DJs``）；
    - 支持每条目的 ``verified: true/false`` 与 ``reading``/``note`` 元数据；
    - 已替换片段立即占位保护，避免短术语二次命中长术语的替换结果；
    - 当传入 ``pinyin_vocab`` 时，自动保护替换结果中的合法拼音序列，防止被编号消歧或 WeText 破坏；
    - 绝不输出连字符 ``-``（防止触发 ``front.py:575`` 切段插入 200ms 静音）。
    """
    if not text or not glossary:
        return text

    wl_set = set(whitelist or ())
    protected_text, placeholders = _protect_annotations(text)

    # 按术语长度降序排序，避免短术语抢先匹配长术语（如 GTA6 先于 GTA，M4A1 先于 M4）
    sorted_terms = sorted(glossary.keys(), key=len, reverse=True)

    result = protected_text
    for term in sorted_terms:
        if term in wl_set:
            continue
        term_val = glossary[term]
        meta = parse_glossary_entry(term, term_val, lang=lang)
        case_sensitive = meta["case_sensitive"]
        verified = meta["verified"]
        replacement = meta["reading"]

        if "-" in replacement:
            replacement = _sanitize_no_hyphen_text(replacement)

        raw_replacement = replacement
        if pinyin_vocab is not None:
            replacement = _wrap_glossary_pinyin_spans(replacement, pinyin_vocab)

        pattern = _build_safe_term_pattern(term, case_sensitive=case_sensitive)
        matched = False

        def _make_placeholder(_m: re.Match, rep: str = replacement) -> str:
            nonlocal matched
            matched = True
            key = f"\x00PRON{len(placeholders)}\x00"
            placeholders[key] = rep
            return key

        result = pattern.sub(_make_placeholder, result)
        if matched:
            if verified and verified_outputs_out is not None:
                for tok in _RESIDUAL_ASCII_TOKEN_RE.findall(raw_replacement):
                    verified_outputs_out.add(tok)
            if not verified and warn_unverified:
                msg = (
                    f"Unverified glossary entry {term!r} -> {raw_replacement!r} was applied; "
                    f"audit and set verified: true after listening verification."
                )
                logger.warning(msg)
                if warnings_out is not None:
                    warnings_out.append(msg)

    return _restore_annotations(result, placeholders)


def detect_residual_warnings(
    text: str,
    pinyin_vocab: Set[str],
    whitelist: Optional[Iterable[str]] = None,
    verified_outputs: Optional[Iterable[str]] = None,
    warnings_out: Optional[List[str]] = None,
) -> List[str]:
    """在术语表与注音编译完成后，检测残留的未覆盖大写缩写（>=2字母）或字母数字代号。

    自动豁免：
    - 合法 IndexTTS 2.0 拼音 token（满足 ``[A-Z]+[1-5]`` 且命中 ``pinyin_vocab``）；
    - 白名单术语（``DEFAULT_RESIDUAL_WHITELIST`` 并集 ``whitelist``，含复数 ``<TERM>s``）；
    - 已听审通过的术语表输出（``verified_outputs``）。
    """
    if not text:
        return []

    exempt: Set[str] = set(DEFAULT_RESIDUAL_WHITELIST)
    if whitelist:
        exempt.update(str(w) for w in whitelist)
    if verified_outputs:
        exempt.update(str(v) for v in verified_outputs)

    found_warnings: List[str] = []
    seen_tokens: Set[str] = set()

    for m in _RESIDUAL_ASCII_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok in seen_tokens:
            continue

        # 1. 豁免合法 2.0 拼音 token（如 AI4, FU5, HANG2, QV4）
        if _PINYIN_TOKEN_SHAPE_RE.match(tok) and tok.isupper() and tok in pinyin_vocab:
            continue

        # 2. 豁免白名单及已验证术语输出
        if tok in exempt:
            continue
        if len(tok) >= 3 and tok.endswith("s") and tok[:-1] in exempt:
            continue

        is_alnum_code = bool(_RESIDUAL_ALNUM_CODE_RE.search(tok))
        is_upper_acronym = bool(_RESIDUAL_UPPER_RE.search(tok))
        if not (is_alnum_code or is_upper_acronym):
            continue

        seen_tokens.add(tok)
        kind = "alphanumeric code" if is_alnum_code else "uppercase acronym"
        msg = (
            f"Residual {kind} {tok!r} detected after glossary & annotation compilation; "
            f"consider adding it to the glossary or whitelist."
        )
        found_warnings.append(msg)
        if warnings_out is not None:
            warnings_out.append(msg)

    return found_warnings


def disambiguate_code_vs_pinyin(text: str, lang: str = "zh") -> str:
    """兼容处理 ``PINYIN_TONE_PATTERN`` 与 ``A1``/``E4`` 等编号的冲突。

    现役 ``TextNormalizer.PINYIN_TONE_PATTERN`` 会将裸文本中的 ``A1``、``E4``、``O2`` 等
    误识别为中文单字母拼音并保护起来，导致：
    - ``A1区`` 未展开为 ``A 一区``，而是直接保留 ``A1`` 被 BPE 编成拼音 token（读作“啊一声”）。

    本函数在跳过 ``<word|reading>`` 标注的前提下，将独立出现的单大写字母+数字编号
    ``[AEO][1-5]`` 展开为字母+数字读法（如 ``A1区`` -> ``A 一区``，``E4通道`` -> ``E 四通道``）；
    若确实需要单字母拼音注音，请使用显式标注 ``<啊|A1>``，不会被本函数改动。
    """
    if not text:
        return text

    protected_text, placeholders = _protect_annotations(text)
    digit_map = _DIGIT_ZH if lang == "zh" else _DIGIT_EN

    def _repl(m: re.Match) -> str:
        letter, digit = m.group(1), m.group(2)
        return f"{letter} {digit_map[digit]}"

    disambiguated = _CODE_PINYIN_CONFLICT_RE.sub(_repl, protected_text)
    return _restore_annotations(disambiguated, placeholders)


def _is_single_latin_letter_piece(token: str) -> bool:
    """判断 BPE token 是否为单个大写拉丁字母片（含或不含前置 '▁'）。"""
    bare = token.lstrip("▁")
    return len(bare) == 1 and "A" <= bare <= "Z"


def _is_acronym_unit_start(tokens: Sequence[str], idx: int) -> Optional[int]:
    """如果 ``tokens[idx:]`` 是一个独立的单字母拼写单元（如 ``['▁', 'F']`` 或 ``['▁B']``），
    返回该单元结束位置（不含），否则返回 None。"""
    if idx >= len(tokens):
        return None
    tok = tokens[idx]
    if tok == "▁":
        if idx + 1 < len(tokens) and _is_single_latin_letter_piece(tokens[idx + 1]) and not tokens[idx + 1].startswith("▁"):
            return idx + 2
        return None
    if tok.startswith("▁") and _is_single_latin_letter_piece(tok):
        return idx + 1
    return None


def _rebalance_split_acronyms(segments: List[List[str]]) -> List[List[str]]:
    """防止硬切边界把连续拆解的单字母缩写（如 ``F B I`` / ``G T A``）劈成两段。"""
    if len(segments) <= 1:
        return segments

    fixed = [list(seg) for seg in segments]
    for i in range(len(fixed) - 1):
        left = fixed[i]
        right = fixed[i + 1]
        if not left or not right:
            continue

        # 检查右侧开头是否为单字母缩写单元
        if _is_acronym_unit_start(right, 0) is None:
            continue

        # 向左回溯左侧末尾连续的单字母缩写单元
        cut = len(left)
        while cut > 0:
            if cut >= 2 and left[cut - 2] == "▁" and _is_single_latin_letter_piece(left[cut - 1]) and not left[cut - 1].startswith("▁"):
                cut -= 2
            elif left[cut - 1].startswith("▁") and _is_single_latin_letter_piece(left[cut - 1]):
                cut -= 1
            else:
                break

        if cut < len(left):
            # 把左侧尾部被劈开的前半段缩写移到右侧开头
            moved = left[cut:]
            fixed[i] = left[:cut]
            fixed[i + 1] = moved + right

    return [seg for seg in fixed if seg]


class V2FrontendAdapter:
    """IndexTTS 2.0 前端增强适配器（零侵入包装现役 TextNormalizer 与 bpe.model）。"""

    def __init__(
        self,
        normalizer: Any = None,
        sp_model: Any = None,
        pinyin_vocab_path: Optional[str] = DEFAULT_PINYIN_VOCAB_PATH,
        glossary_path: Optional[Union[str, Path]] = None,
        glossary_paths: Optional[Sequence[Union[str, Path]]] = None,
        game_glossary_path: Optional[Union[str, Path]] = None,
        glossary: Optional[Mapping[str, Any]] = None,
        whitelist: Optional[Iterable[str]] = None,
        warn_unverified: bool = False,
    ) -> None:
        self.normalizer = normalizer
        # 确保不走现役 front.py 里大小写不敏感的 apply_glossary_terms
        if self.normalizer is not None and hasattr(self.normalizer, "enable_glossary"):
            self.normalizer.enable_glossary = False
        self.sp_model = sp_model
        resolved_vocab_path = str(pinyin_vocab_path) if pinyin_vocab_path else DEFAULT_PINYIN_VOCAB_PATH
        self.pinyin_vocab_path = resolved_vocab_path
        self.pinyin_vocab = load_pinyin_vocab(resolved_vocab_path)

        paths_to_load: List[str] = []
        if glossary_paths:
            paths_to_load.extend(str(p) for p in glossary_paths if p)
        if glossary_path:
            paths_to_load.append(str(glossary_path))
        if game_glossary_path:
            if not paths_to_load and _DEFAULT_COMMON_GLOSSARY_PATH.is_file():
                paths_to_load.append(str(_DEFAULT_COMMON_GLOSSARY_PATH))
            paths_to_load.append(str(game_glossary_path))

        self.glossary_paths: List[str] = paths_to_load
        self.glossary_path: Optional[str] = paths_to_load[-1] if paths_to_load else None
        self.glossary: Dict[str, Any] = {}
        self.whitelist: Set[str] = set()
        if paths_to_load:
            loaded_terms, loaded_wl = load_layered_glossary(paths_to_load)
            self.glossary.update(loaded_terms)
            self.whitelist.update(loaded_wl)
        if glossary:
            self.glossary.update(glossary)
        if whitelist:
            self.whitelist.update(whitelist)

        self.warn_unverified: bool = bool(warn_unverified)
        self.glossary_metadata: Dict[str, Dict[str, Any]] = {
            term: parse_glossary_entry(term, val)
            for term, val in self.glossary.items()
        }
        self.glossary_sha256: str = compute_glossary_sha256(self.glossary, self.whitelist)
        self.last_warnings: List[str] = []

    def is_term_verified(self, term: str) -> bool:
        """查询术语表条目是否已标记为 ``verified: true``。"""
        meta = self.glossary_metadata.get(term)
        return bool(meta and meta.get("verified", False))

    def attach_model_components(
        self,
        normalizer: Any = None,
        sp_model: Any = None,
    ) -> None:
        """动态绑定已加载的 IndexTTS2 TextNormalizer 与 SentencePiece 模型。"""
        if normalizer is not None:
            self.normalizer = normalizer
            if hasattr(self.normalizer, "enable_glossary"):
                self.normalizer.enable_glossary = False
        if sp_model is not None:
            self.sp_model = sp_model

    def detect_lang(self, text: str) -> str:
        """在不被 ``<word|reading>`` 干扰的前提下判断语言（``zh`` 或 ``en``）。"""
        stripped = PRON_ANNOTATION_PATTERN.sub(lambda m: m.group(1), text)
        if self.normalizer is not None and hasattr(self.normalizer, "use_chinese"):
            return "zh" if self.normalizer.use_chinese(stripped) else "en"
        return "zh" if re.search(r"[\u4e00-\u9fff]", stripped) else "en"

    def normalize_with_warnings(self, text: str) -> Tuple[str, List[str]]:
        """线程安全、无共享状态的 2.0 增强归一化流水线，返回 ``(normalized_text, warnings)``。

        0. ``_normalize_fullwidth_alnum(text)``（仅将全角 ASCII 字母/数字如 ``ＦＩＢ``/``Ｍ７`` 归一化，保留 ``……`` 等中文标点）
        1. ``apply_glossary_safe``（带词边界、大小写敏感、复数缩写、白名单、保护标注）
        2. ``disambiguate_code_vs_pinyin``（解决 ``A1``/``E4`` 与 ``PINYIN_TONE_PATTERN`` 冲突）
        3. 现役 ``TextNormalizer.normalize()``（保留数字/日期/人名/技术术语归一化，同时保护标注）
        4. ``compile_pron_annotations``（将 ``<word|reading>`` 编译为 2.0 裸大写拼音或安全文本）
        5. ``detect_residual_warnings``（检测残留未覆盖大写缩写或字母数字代号，豁免合法拼音与白名单）
        """
        warnings_list: List[str] = []
        if not text:
            return "", warnings_list

        alnum_text = _normalize_fullwidth_alnum(text)
        lang = self.detect_lang(alnum_text)
        verified_outputs: Set[str] = set()
        step1 = apply_glossary_safe(
            alnum_text,
            self.glossary,
            lang=lang,
            whitelist=self.whitelist,
            pinyin_vocab=self.pinyin_vocab,
            warnings_out=warnings_list,
            warn_unverified=self.warn_unverified,
            verified_outputs_out=verified_outputs,
        )
        step2 = disambiguate_code_vs_pinyin(step1, lang=lang)
        step3 = self.normalizer.normalize(step2) if self.normalizer is not None else step2
        step4 = compile_pron_annotations(step3, self.pinyin_vocab, warnings_out=warnings_list)
        detect_residual_warnings(
            step4,
            self.pinyin_vocab,
            whitelist=self.whitelist,
            verified_outputs=verified_outputs,
            warnings_out=warnings_list,
        )
        return step4, warnings_list

    def normalize(self, text: str) -> str:
        """执行完整的 2.0 增强归一化流水线（单线程兼容接口；多线程请使用 ``normalize_with_warnings``）。"""
        normalized, warnings_list = self.normalize_with_warnings(text)
        self.last_warnings = warnings_list
        return normalized

    def tokenize_normalized(self, normalized: str) -> List[str]:
        """对已完成 ``normalize()`` 的文本执行 ``tokenize_by_CJK_char`` + ``bpe.model`` 切词，避免重复归一化。"""
        if self.sp_model is None:
            raise ValueError("sp_model is not configured")
        from indextts.utils.common import tokenize_by_CJK_char

        cjk_text = tokenize_by_CJK_char(normalized)
        return self.sp_model.Encode(cjk_text, out_type=str)

    def tokenize(self, text: str) -> List[str]:
        """运行增强归一化 + ``tokenize_by_CJK_char`` + ``bpe.model``，返回 token 字符串列表。"""
        normalized = self.normalize(text)
        return self.tokenize_normalized(normalized)

    def encode(self, text: str) -> List[int]:
        """运行增强归一化 + ``tokenize_by_CJK_char`` + ``bpe.model``，返回 token ID 列表。"""
        if self.sp_model is None:
            raise ValueError("sp_model is not configured")
        from indextts.utils.common import tokenize_by_CJK_char

        normalized = self.normalize(text)
        cjk_text = tokenize_by_CJK_char(normalized)
        return self.sp_model.Encode(cjk_text, out_type=int)

    @staticmethod
    def split_segments_safe(
        tokenized: List[str],
        max_text_tokens_per_segment: int = 120,
        quick_streaming_tokens: int = 0,
    ) -> List[List[str]]:
        """调用现役 ``TextTokenizer.split_segments_by_token`` 并保护拆解后的缩写不被边界劈开。"""
        from indextts.utils.front import TextTokenizer

        raw_segments = TextTokenizer.split_segments_by_token(
            tokenized,
            TextTokenizer.punctuation_marks_tokens,
            max_text_tokens_per_segment=max_text_tokens_per_segment,
            quick_streaming_tokens=quick_streaming_tokens,
        )
        return _rebalance_split_acronyms(raw_segments)
