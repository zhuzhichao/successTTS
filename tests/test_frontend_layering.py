"""CPU unit tests for P1-3: Glossary Layering, Verified Metadata, Content Hash,
NFKC Normalization, Plural Acronyms, and Residual Acronym/Alphanumeric Warnings.

Designed to run completely offline on CPU (CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import yaml

from successtts.frontend import (
    DEFAULT_BPE_MODEL_PATH,
    DEFAULT_PINYIN_VOCAB_PATH,
    GLOSSARY_COMMON_PATH,
    GLOSSARY_GTA6_PATH,
    GLOSSARY_HYBRID_PATH,
    V2FrontendAdapter,
    apply_glossary_safe,
    compute_glossary_sha256,
    detect_residual_warnings,
    load_glossary_yaml,
    load_layered_glossary,
    load_pinyin_vocab,
    parse_glossary_entry,
    resolve_glossary_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

LISTENING_VERIFIED_TERMS = frozenset({
    "FIB",
    "IAA",
    "RPG",
    "M7",
    "SexyyRed",
    "BigSexyy",
    "Slop.ai",
    "GPS",
    "DNA",
    "ATM",
    "VIP",
    "DJ",
    "D10",
    "Snapmatic",
    "Bodega",
})


def _find_indextts_repo() -> Path:
    env_repo = os.environ.get("SUCCESSTTS_INDEXTTS_REPO") or os.environ.get("INDEXTTS_REPO_DIR")
    if env_repo:
        return Path(env_repo)
    return REPO_ROOT.parent / "indextts" / "index-tts"


def _find_model_file(filename: str, env_var: str) -> Path:
    explicit = os.environ.get(env_var)
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    for base in (
        os.environ.get("SUCCESSTTS_MODEL_DIR"),
        os.environ.get("INDEXTTS_MODEL_DIR"),
        str(_find_indextts_repo() / "checkpoints"),
        str(REPO_ROOT / "checkpoints"),
    ):
        if base:
            cand = Path(base) / filename
            if cand.is_file():
                return cand
    return Path(DEFAULT_PINYIN_VOCAB_PATH if filename == "pinyin.vocab" else DEFAULT_BPE_MODEL_PATH)


def _ensure_vocab_path(tmpdir: str) -> str:
    real = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
    if real.is_file():
        return str(real)
    # Fallback minimal vocab for environments without checkpoints
    fallback = Path(tmpdir) / "pinyin.vocab"
    fallback.write_text(
        "\n".join(["AI4", "FU5", "BI4", "YOU1", "SI1", "HANG2", "QV4"]) + "\n",
        encoding="utf-8",
    )
    return str(fallback)


class TestGlossaryLayeringAndMetadata(unittest.TestCase):
    def test_builtin_layered_glossaries_exist_and_resolve(self) -> None:
        self.assertTrue(GLOSSARY_HYBRID_PATH.is_file())
        self.assertTrue(GLOSSARY_COMMON_PATH.is_file())
        self.assertTrue(GLOSSARY_GTA6_PATH.is_file())

        self.assertEqual(resolve_glossary_path("common"), GLOSSARY_COMMON_PATH)
        self.assertEqual(resolve_glossary_path("glossary_common.yaml"), GLOSSARY_COMMON_PATH)
        self.assertEqual(resolve_glossary_path("gta6"), GLOSSARY_GTA6_PATH)
        self.assertEqual(resolve_glossary_path("glossary_gta6.yaml"), GLOSSARY_GTA6_PATH)
        self.assertEqual(resolve_glossary_path("hybrid"), GLOSSARY_HYBRID_PATH)

    def test_common_removes_kg_collision_and_separates_gta6(self) -> None:
        common_terms, common_wl = load_glossary_yaml(str(GLOSSARY_COMMON_PATH))
        gta6_terms, _ = load_glossary_yaml(str(GLOSSARY_GTA6_PATH))

        self.assertNotIn("KG", common_terms)
        self.assertNotIn("FIB", common_terms)
        self.assertNotIn("IAA", common_terms)
        self.assertNotIn("SexyyRed", common_terms)

        for expected in ("RPG", "NPC", "HP", "MP", "GPU", "VIP", "GPS", "DNA", "ATM", "DJ"):
            self.assertIn(expected, common_terms)
        for expected_wl in ("BOSS", "OK", "APP", "CPU"):
            self.assertIn(expected_wl, common_wl)

        for expected_gta6 in ("FIB", "IAA", "M7", "D10", "Y酒店", "SexyyRed", "BigSexyy", "Snapmatic", "Bodega", "Slop.ai"):
            self.assertIn(expected_gta6, gta6_terms)

    def test_verified_metadata_exact_set_and_backward_compat(self) -> None:
        merged_terms, _ = load_layered_glossary([GLOSSARY_COMMON_PATH, GLOSSARY_GTA6_PATH])
        verified_terms = {
            term
            for term, raw in merged_terms.items()
            if parse_glossary_entry(term, raw)["verified"]
        }
        self.assertEqual(verified_terms, LISTENING_VERIFIED_TERMS)

        # Backward compatibility: plain string entry
        plain = parse_glossary_entry("FOO", "福")
        self.assertEqual(plain["reading"], "福")
        self.assertFalse(plain["verified"])
        self.assertTrue(plain["case_sensitive"])

        # Metadata dict with reading/verified/note
        meta = parse_glossary_entry(
            "FIB",
            {"reading": "AI4 FU5 AI4 BI4", "verified": True, "note": "listening-verified"},
        )
        self.assertEqual(meta["reading"], "AI4 FU5 AI4 BI4")
        self.assertTrue(meta["verified"])
        self.assertEqual(meta["note"], "listening-verified")

        # Legacy zh/en dict
        legacy = parse_glossary_entry(
            "Snapmatic",
            {"zh": "斯纳普马蒂克", "en": "Snapmatic", "case_sensitive": False},
            lang="zh",
        )
        self.assertEqual(legacy["reading"], "斯纳普马蒂克")
        self.assertFalse(legacy["case_sensitive"])
        self.assertFalse(legacy["verified"])

    def test_layer_merging_and_conflict_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            base_yaml = Path(tmpdir) / "base.yaml"
            overlay_yaml = Path(tmpdir) / "overlay.yaml"

            base_yaml.write_text(
                yaml.safe_dump(
                    {
                        "whitelist": ["BOSS", "OK"],
                        "terms": {
                            "RPG": {"reading": "阿皮吉", "verified": True},
                            "M7": {"reading": "基础七", "verified": False},
                            "SHARED": "基础读音",
                        },
                    },
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )
            overlay_yaml.write_text(
                yaml.safe_dump(
                    {
                        "whitelist": ["VIP"],
                        "terms": {
                            "M7": {"reading": "艾姆七", "verified": True, "note": "overlay override"},
                            "SHARED": {"reading": "叠加读音", "verified": True},
                            "FIB": {"reading": "AI4 FU5 AI4 BI4", "verified": True},
                            "OK": {"reading": "欧凯", "verified": False},
                        },
                    },
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                glossary_paths=[base_yaml, overlay_yaml],
            )
            self.assertEqual(adapter.glossary_metadata["RPG"]["reading"], "阿皮吉")
            self.assertEqual(adapter.glossary_metadata["M7"]["reading"], "艾姆七")
            self.assertTrue(adapter.is_term_verified("M7"))
            self.assertEqual(adapter.glossary_metadata["SHARED"]["reading"], "叠加读音")
            self.assertIn("BOSS", adapter.whitelist)
            self.assertIn("VIP", adapter.whitelist)
            # Overlay explicitly mapped OK in terms, overriding base whitelist
            self.assertNotIn("OK", adapter.whitelist)

            out, warns = adapter.normalize_with_warnings("BOSS带着M7和RPG找FIB，SHARED说OK")
            self.assertIn("BOSS", out)
            self.assertIn("艾姆七", out)
            self.assertIn("阿皮吉", out)
            self.assertIn("AI4 FU5 AI4 BI4", out)
            self.assertIn("叠加读音", out)
            self.assertIn("欧凯", out)
            self.assertEqual(warns, [])

    def test_game_glossary_path_auto_loads_common_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                game_glossary_path=GLOSSARY_GTA6_PATH,
            )
            # Both common and GTA 6 terms are active
            self.assertIn("RPG", adapter.glossary)
            self.assertIn("FIB", adapter.glossary)
            self.assertNotIn("KG", adapter.glossary)
            self.assertTrue(adapter.is_term_verified("FIB"))
            self.assertTrue(adapter.is_term_verified("RPG"))
            self.assertFalse(adapter.is_term_verified("NPC"))

            out, warns = adapter.normalize_with_warnings("FIB拿着RPG在Y酒店找SexyyRed")
            self.assertIn("AI4 FU5 AI4 BI4", out)
            self.assertIn("阿皮吉", out)
            self.assertIn("歪酒店", out)
            self.assertIn("塞克西雷德", out)
            self.assertEqual(warns, [])

    def test_glossary_sha256_deterministic_and_sensitive_to_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            a1 = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                glossary={"FIB": {"reading": "AI4 FU5 AI4 BI4", "verified": True}, "RPG": "阿皮吉"},
                whitelist=["BOSS", "OK"],
            )
            a2 = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                glossary={"RPG": "阿皮吉", "FIB": {"verified": True, "reading": "AI4 FU5 AI4 BI4"}},
                whitelist=["OK", "BOSS"],
            )
            self.assertEqual(len(a1.glossary_sha256), 64)
            self.assertEqual(a1.glossary_sha256, a2.glossary_sha256)

            # Changing a reading changes the hash
            a_reading_changed = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                glossary={"FIB": {"reading": "艾夫艾比", "verified": True}, "RPG": "阿皮吉"},
                whitelist=["BOSS", "OK"],
            )
            self.assertNotEqual(a1.glossary_sha256, a_reading_changed.glossary_sha256)

            # Changing verified metadata changes the hash
            a_verified_changed = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                glossary={"FIB": {"reading": "AI4 FU5 AI4 BI4", "verified": False}, "RPG": "阿皮吉"},
                whitelist=["BOSS", "OK"],
            )
            self.assertNotEqual(a1.glossary_sha256, a_verified_changed.glossary_sha256)

            # Changing whitelist changes the hash
            a_wl_changed = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                glossary={"FIB": {"reading": "AI4 FU5 AI4 BI4", "verified": True}, "RPG": "阿皮吉"},
                whitelist=["BOSS", "OK", "APP"],
            )
            self.assertNotEqual(a1.glossary_sha256, a_wl_changed.glossary_sha256)

            # Common alone vs common + gta6 produce different hashes
            h_common = compute_glossary_sha256(*load_glossary_yaml(str(GLOSSARY_COMMON_PATH)))
            h_layered = compute_glossary_sha256(*load_layered_glossary([GLOSSARY_COMMON_PATH, GLOSSARY_GTA6_PATH]))
            self.assertNotEqual(h_common, h_layered)

    def test_warn_unverified_emits_warning_only_for_unverified_terms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                game_glossary_path=GLOSSARY_GTA6_PATH,
                warn_unverified=True,
            )
            # Verified terms: no warning
            _, warns_v = adapter.normalize_with_warnings("FIB和IAA通过GPS定位了M7")
            self.assertEqual(warns_v, [])

            # Unverified term (NPC): emits non-fatal warning
            out_u, warns_u = adapter.normalize_with_warnings("这群NPC正在巡逻")
            self.assertIn("恩皮西", out_u)
            self.assertTrue(any("Unverified glossary entry 'NPC'" in w for w in warns_u))


class TestNFKCPluralsAndResidualWarnings(unittest.TestCase):
    def test_nfkc_fullwidth_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                game_glossary_path=GLOSSARY_GTA6_PATH,
            )
            out, warns = adapter.normalize_with_warnings("ＦＩＢ用ＧＰＳ追踪Ｍ７")
            self.assertIn("AI4 FU5 AI4 BI4", out)
            self.assertIn("吉皮艾斯", out)
            self.assertIn("艾姆七", out)
            self.assertEqual(warns, [])

    def test_ellipsis_and_chinese_punctuation_preserved_with_fullwidth_alnum(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                game_glossary_path=GLOSSARY_GTA6_PATH,
            )
            out_ell, warns_ell = adapter.normalize_with_warnings("天啊……我的头……")
            self.assertEqual(out_ell, "天啊……我的头……")
            self.assertNotIn("......", out_ell)
            self.assertEqual(warns_ell, [])

            # Mixed Chinese punctuation + full-width alphanumerics
            out_mix, warns_mix = adapter.normalize_with_warnings("ＦＩＢ来了……快拿着Ｍ７走——别回头！？")
            self.assertIn("……", out_mix)
            self.assertNotIn("......", out_mix)
            self.assertIn("——", out_mix)
            self.assertIn("！？", out_mix)
            self.assertIn("AI4 FU5 AI4 BI4", out_mix)
            self.assertIn("艾姆七", out_mix)
            self.assertEqual(warns_mix, [])

    def test_plural_acronyms_and_case_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                game_glossary_path=GLOSSARY_GTA6_PATH,
            )
            out, warns = adapter.normalize_with_warnings(
                "这群NPCs和两位DJs正在用snapmatic拍sexyyred和SLOP.AI"
            )
            self.assertIn("恩皮西", out)
            self.assertIn("迪杰", out)
            self.assertIn("斯纳普马蒂克", out)
            self.assertIn("塞克西雷德", out)
            self.assertIn("斯洛普点诶艾", out)
            self.assertEqual(warns, [])

            # Ensure plural matching does not break case sensitivity on lowercase words
            safe = apply_glossary_safe("ids and ais stay lowercase", adapter.glossary)
            self.assertEqual(safe, "ids and ais stay lowercase")

    def test_residual_acronym_and_alphanumeric_warnings_and_exemptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            # Empty glossary adapter to test residual detection directly
            adapter = V2FrontendAdapter(pinyin_vocab_path=vocab_path)

            # Should catch XYZ, AK47, F16
            _, warns_bad = adapter.normalize_with_warnings("发现未知组织XYZ携带AK47和F16战机")
            self.assertTrue(any("'XYZ'" in w for w in warns_bad), f"Expected XYZ warning, got {warns_bad}")
            self.assertTrue(any("'AK47'" in w for w in warns_bad), f"Expected AK47 warning, got {warns_bad}")
            self.assertTrue(any("'F16'" in w for w in warns_bad), f"Expected F16 warning, got {warns_bad}")

            # Should NOT false-alarm on valid pinyin tokens (AI4, FU5, HANG2) or whitelisted terms (GPS, DNA, RPG, BOSS, OK, ATM, VIP, DJ, APP, CPU, GPU)
            _, warns_clean = adapter.normalize_with_warnings(
                "请用GPS查DNA和RPG，BOSS说OK，通过APP看CPU和GPU，VIP找DJ去ATM，喊<艾|AI4><福|FU5><行|HANG2>"
            )
            self.assertEqual(warns_clean, [], f"Unexpected false-alarm warnings: {warns_clean}")

            # Direct helper test: verified glossary output tokens are exempt
            vocab = load_pinyin_vocab(vocab_path)
            w_exempt = detect_residual_warnings(
                "目标代号 Q99 已确认",
                pinyin_vocab=vocab,
                verified_outputs={"Q99"},
            )
            self.assertEqual(w_exempt, [])

    def test_normalize_with_warnings_residual_thread_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = _ensure_vocab_path(tmpdir)
            adapter = V2FrontendAdapter(
                pinyin_vocab_path=vocab_path,
                game_glossary_path=GLOSSARY_GTA6_PATH,
            )

            def worker(idx: int) -> Tuple[int, str, List[str]]:
                if idx % 2 == 0:
                    text = "ＦＩＢ携带M7前往Y酒店"
                else:
                    text = "未知代号XYZ与F16进入区域"
                norm, warns = adapter.normalize_with_warnings(text)
                return idx, norm, warns

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(worker, range(64)))

            for idx, norm, warns in results:
                if idx % 2 == 0:
                    self.assertEqual(warns, [], f"Warning leaked to clean call idx={idx}: {warns}")
                    self.assertIn("AI4 FU5 AI4 BI4", norm)
                else:
                    self.assertTrue(any("'XYZ'" in w for w in warns))
                    self.assertTrue(any("'F16'" in w for w in warns))

    def test_layered_common_and_gta6_zero_unk_with_real_bpe(self) -> None:
        pinyin_vocab_path = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
        bpe_model_path = _find_model_file("bpe.model", "SUCCESSTTS_BPE_MODEL_PATH")
        if not pinyin_vocab_path.is_file() or not bpe_model_path.is_file():
            self.skipTest("Local pinyin.vocab / bpe.model not available")

        indextts_repo = _find_indextts_repo()
        if indextts_repo.is_dir() and str(indextts_repo) not in sys.path:
            sys.path.insert(0, str(indextts_repo))
        try:
            from indextts.utils.common import tokenize_by_CJK_char  # type: ignore
            from sentencepiece import SentencePieceProcessor  # type: ignore
        except ImportError as exc:
            self.skipTest(f"Optional indextts/sentencepiece dependency not available: {exc}")

        sp = SentencePieceProcessor(model_file=str(bpe_model_path))
        unk_id = sp.unk_id()
        adapter = V2FrontendAdapter(
            normalizer=None,
            sp_model=sp,
            pinyin_vocab_path=str(pinyin_vocab_path),
            game_glossary_path=GLOSSARY_GTA6_PATH,
        )
        for term in adapter.glossary.keys():
            norm, warns = adapter.normalize_with_warnings(f"任务目标 {term} 已确认")
            self.assertNotIn("-", norm, f"Hyphen leaked for {term}: {norm!r}")
            self.assertEqual(warns, [], f"Unexpected residual warning for {term}: {warns}")
            ids = sp.Encode(tokenize_by_CJK_char(norm), out_type=int)
            self.assertNotIn(unk_id, ids, f"<unk> generated for {term}: {norm!r}")


if __name__ == "__main__":
    unittest.main()
