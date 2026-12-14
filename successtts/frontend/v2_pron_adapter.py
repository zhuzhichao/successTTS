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

import logging
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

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

    # 全大写缩写强制区分大小写
    is_all_upper_ascii = bool(re.fullmatch(r"[A-Z0-9]+", term)) and any(c.isalpha() for c in term)
    flags = 0 if (case_sensitive or is_all_upper_ascii) else re.IGNORECASE
    return re.compile(f"{prefix}{escaped}{suffix}", flags)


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
) -> str:
    """修复词边界与大小写敏感的术语表安全替换函数。

    特性：
    - 保护 ``<word|reading>`` 标注内部不被替换；
    - 支持 ``whitelist``（如 ``BOSS``, ``OK``, ``APP``, ``CPU``）跳过替换；
    - 对 ASCII 术语加拉丁词边界 ``(?<![A-Za-z0-9])...(?![A-Za-z0-9])``；
    - 严格区分大小写（禁止对缩写使用 ``re.IGNORECASE``），防止 ``AI/ID/CD/HP/MP`` 误伤
      ``MAIN/VIDEO/SAID/CHIP``；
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
        case_sensitive = True
        if isinstance(term_val, dict):
            case_sensitive = bool(term_val.get("case_sensitive", True))
            replacement = term_val.get(lang, term_val.get("zh", term_val.get("en", term)))
        else:
            replacement = str(term_val)

        if "-" in replacement:
            replacement = _sanitize_no_hyphen_text(replacement)

        if pinyin_vocab is not None:
            replacement = _wrap_glossary_pinyin_spans(replacement, pinyin_vocab)

        pattern = _build_safe_term_pattern(term, case_sensitive=case_sensitive)

        def _make_placeholder(_m: re.Match, rep: str = replacement) -> str:
            key = f"\x00PRON{len(placeholders)}\x00"
            placeholders[key] = rep
            return key

        result = pattern.sub(_make_placeholder, result)

    return _restore_annotations(result, placeholders)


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
        glossary_path: Optional[str] = None,
        glossary: Optional[Mapping[str, Any]] = None,
        whitelist: Optional[Iterable[str]] = None,
    ) -> None:
        self.normalizer = normalizer
        # 确保不走现役 front.py 里大小写不敏感的 apply_glossary_terms
        if self.normalizer is not None and hasattr(self.normalizer, "enable_glossary"):
            self.normalizer.enable_glossary = False
        self.sp_model = sp_model
        resolved_vocab_path = str(pinyin_vocab_path) if pinyin_vocab_path else DEFAULT_PINYIN_VOCAB_PATH
        self.pinyin_vocab_path = resolved_vocab_path
        self.pinyin_vocab = load_pinyin_vocab(resolved_vocab_path)

        self.glossary_path: Optional[str] = str(glossary_path) if glossary_path else None
        self.glossary: Dict[str, Any] = {}
        self.whitelist: Set[str] = set(whitelist or ())
        if glossary_path:
            loaded_terms, loaded_wl = load_glossary_yaml(str(glossary_path))
            self.glossary.update(loaded_terms)
            self.whitelist.update(loaded_wl)
        if glossary:
            self.glossary.update(glossary)

        self.last_warnings: List[str] = []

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

        1. ``apply_glossary_safe``（带词边界、大小写敏感、白名单、保护标注）
        2. ``disambiguate_code_vs_pinyin``（解决 ``A1``/``E4`` 与 ``PINYIN_TONE_PATTERN`` 冲突）
        3. 现役 ``TextNormalizer.normalize()``（保留数字/日期/人名/技术术语归一化，同时保护标注）
        4. ``compile_pron_annotations``（将 ``<word|reading>`` 编译为 2.0 裸大写拼音或安全文本）
        """
        warnings_list: List[str] = []
        if not text:
            return "", warnings_list

        lang = self.detect_lang(text)
        step1 = apply_glossary_safe(
            text,
            self.glossary,
            lang=lang,
            whitelist=self.whitelist,
            pinyin_vocab=self.pinyin_vocab,
        )
        step2 = disambiguate_code_vs_pinyin(step1, lang=lang)
        step3 = self.normalizer.normalize(step2) if self.normalizer is not None else step2
        step4 = compile_pron_annotations(step3, self.pinyin_vocab, warnings_out=warnings_list)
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
