"""Integration unit tests for successtts.frontend, SuccessTTSEngine, and AsyncDubbingPipeline Stage 1.

Designed to run completely offline on CPU (CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="").
Validates against the real checkpoints/pinyin.vocab and checkpoints/bpe.model when present.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from successtts import (
    DEFAULT_SAMPLING_RATE,
    GLOSSARY_A_PINYIN_PATH,
    GLOSSARY_B_HOMOPHONE_PATH,
    SAVE_POLICY_ID,
    AsyncDubbingPipeline,
    DubbingJob,
    SuccessTTSEngine,
    V2FrontendAdapter,
    apply_glossary_safe,
    compile_pron_annotations,
    disambiguate_code_vs_pinyin,
    resolve_glossary_path,
)
from successtts import server as server_mod
from successtts.frontend import (
    DEFAULT_BPE_MODEL_PATH,
    DEFAULT_PINYIN_VOCAB_PATH,
    is_cmu_arpabet,
    load_glossary_yaml,
    load_pinyin_vocab,
    normalize_pinyin_token,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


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


class TestFrontendAssetsAndGlossary(unittest.TestCase):
    def test_builtin_glossary_resolution_and_loading(self) -> None:
        self.assertTrue(GLOSSARY_A_PINYIN_PATH.is_file())
        self.assertTrue(GLOSSARY_B_HOMOPHONE_PATH.is_file())

        self.assertEqual(resolve_glossary_path(None), GLOSSARY_A_PINYIN_PATH)
        self.assertEqual(resolve_glossary_path(""), GLOSSARY_A_PINYIN_PATH)
        self.assertEqual(resolve_glossary_path("a"), GLOSSARY_A_PINYIN_PATH)
        self.assertEqual(resolve_glossary_path("glossary_a_pinyin.yaml"), GLOSSARY_A_PINYIN_PATH)
        self.assertEqual(resolve_glossary_path("b"), GLOSSARY_B_HOMOPHONE_PATH)
        self.assertEqual(resolve_glossary_path("glossary_b_homophone.yaml"), GLOSSARY_B_HOMOPHONE_PATH)

        terms_a, wl_a = load_glossary_yaml(str(GLOSSARY_A_PINYIN_PATH))
        terms_b, wl_b = load_glossary_yaml(str(GLOSSARY_B_HOMOPHONE_PATH))
        self.assertIn("FBI", terms_a)
        self.assertIn("GTA6", terms_a)
        self.assertIn("BOSS", wl_a)
        self.assertIn("FBI", terms_b)
        self.assertIn("GTA6", terms_b)
        self.assertIn("BOSS", wl_b)

    def test_real_pinyin_vocab_and_bpe_zero_unk(self) -> None:
        pinyin_vocab_path = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
        bpe_model_path = _find_model_file("bpe.model", "SUCCESSTTS_BPE_MODEL_PATH")
        if not pinyin_vocab_path.is_file() or not bpe_model_path.is_file():
            self.skipTest(
                f"Local model files not available (pinyin.vocab={pinyin_vocab_path}, bpe.model={bpe_model_path})"
            )

        indextts_repo = _find_indextts_repo()
        if indextts_repo.is_dir() and str(indextts_repo) not in sys.path:
            sys.path.insert(0, str(indextts_repo))

        try:
            from indextts.utils.common import tokenize_by_CJK_char  # type: ignore
            from sentencepiece import SentencePieceProcessor  # type: ignore
        except ImportError as exc:
            self.skipTest(f"Optional indextts/sentencepiece dependency not available: {exc}")

        pinyin_vocab = load_pinyin_vocab(str(pinyin_vocab_path))
        self.assertEqual(len(pinyin_vocab), 1728)

        sp = SentencePieceProcessor(model_file=str(bpe_model_path))
        unk_id = sp.unk_id()

        # Verify every replacement in glossary A & B yields 0 <unk> and no hyphens
        for g_path in (GLOSSARY_A_PINYIN_PATH, GLOSSARY_B_HOMOPHONE_PATH):
            adapter = V2FrontendAdapter(
                normalizer=None,
                sp_model=sp,
                pinyin_vocab_path=str(pinyin_vocab_path),
                glossary_path=str(g_path),
            )
            for term in adapter.glossary.keys():
                sample = f"任务目标 {term} 已确认"
                norm = adapter.normalize(sample)
                self.assertNotIn("-", norm, f"Hyphen leaked for {term} in {g_path.name}: {norm!r}")
                ids = sp.Encode(tokenize_by_CJK_char(norm), out_type=int)
                self.assertNotIn(
                    unk_id,
                    ids,
                    f"<unk> generated for term={term!r} in {g_path.name}: norm={norm!r}",
                )

    def test_pron_compilation_glossary_safety_and_code_disambiguation(self) -> None:
        pinyin_vocab_path = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
        if not pinyin_vocab_path.is_file():
            self.skipTest(f"Local pinyin.vocab not available: {pinyin_vocab_path}")
        pinyin_vocab = load_pinyin_vocab(str(pinyin_vocab_path))

        # jqx+u -> v normalization
        self.assertEqual(normalize_pinyin_token("qu4"), "QV4")
        self.assertEqual(normalize_pinyin_token("jue2"), "JVE2")
        self.assertEqual(normalize_pinyin_token("jiu4"), "JIU4")

        # Multi-character pinyin & jqx correction
        self.assertEqual(
            compile_pron_annotations("银行的<行|HANG2>长快<去|QU4>重庆", pinyin_vocab),
            "银行的 HANG2 长快 QV4 重庆",
        )

        # 2.5 CMU/ARPAbet safe fallback with warning
        self.assertTrue(is_cmu_arpabet("AY1 . EY1 . EY1"))
        warnings_list: List[str] = []
        compiled_cmu = compile_pron_annotations(
            "<IAA|AY1 . EY1 . EY1>介入调查", pinyin_vocab, warnings_out=warnings_list
        )
        self.assertEqual(compiled_cmu, "I A A 介入调查")
        self.assertGreaterEqual(len(warnings_list), 1)

        # Case-sensitive & word-boundary safety + whitelist
        terms_b, wl_b = load_glossary_yaml(str(GLOSSARY_B_HOMOPHONE_PATH))
        safe_out = apply_glossary_safe(
            "MAIN VIDEO SAID CHIP BOSS OK 和 FBI 的 <FBI|F B I> 档案",
            terms_b,
            whitelist=wl_b,
            pinyin_vocab=pinyin_vocab,
        )
        for intact in ("MAIN", "VIDEO", "SAID", "CHIP", "BOSS", "OK", "<FBI|F B I>"):
            self.assertIn(intact, safe_out)
        self.assertIn("艾夫比艾", safe_out)

        # A1/E4 code vs pinyin conflict disambiguation
        self.assertEqual(disambiguate_code_vs_pinyin("前往A1区和E4通道，喊<啊|A1>"), "前往A 一区和E 四通道，喊<啊|A1>")


class TestEngineAndPipelineStage1Integration(unittest.TestCase):
    def test_engine_stage1_prefetch_with_frontend_v2_pinyin_and_homophone(self) -> None:
        pinyin_vocab_path = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
        bpe_model_path = _find_model_file("bpe.model", "SUCCESSTTS_BPE_MODEL_PATH")
        if not pinyin_vocab_path.is_file() or not bpe_model_path.is_file():
            self.skipTest(
                f"Local model files not available (pinyin.vocab={pinyin_vocab_path}, bpe.model={bpe_model_path})"
            )

        indextts_repo = _find_indextts_repo()
        if indextts_repo.is_dir() and str(indextts_repo) not in sys.path:
            sys.path.insert(0, str(indextts_repo))
        try:
            from sentencepiece import SentencePieceProcessor  # type: ignore
        except ImportError as exc:
            self.skipTest(f"sentencepiece not available: {exc}")

        sp = SentencePieceProcessor(model_file=str(bpe_model_path))
        unk_id = sp.unk_id()

        # Glossary A (pinyin)
        engine_a = SuccessTTSEngine(
            profile="pc_16g",
            lazy_load=True,
            frontend_v2=True,
            glossary_path="glossary_a_pinyin.yaml",
            pinyin_vocab_path=str(pinyin_vocab_path),
        )
        assert engine_a.frontend_adapter is not None
        engine_a.frontend_adapter.attach_model_components(sp_model=sp)

        prep_a = engine_a.prepare_cpu_inputs(
            text="FBI在A1区发现<行|HANG2>长，BOSS说OK",
            spk_audio_prompt="ref_hero.wav",
        )
        self.assertTrue(prep_a["frontend_v2_normalized"])
        self.assertIn("AI4 FU5 BI4 AI4", prep_a["text"])
        self.assertIn("A 一区", prep_a["text"])
        self.assertIn("HANG2", prep_a["text"])
        self.assertIn("BOSS", prep_a["text"])
        self.assertIn("OK", prep_a["text"])
        self.assertIsNotNone(prep_a["text_tokens"])
        token_ids_a = [sp.PieceToId(tok) for tok in prep_a["text_tokens"]]
        self.assertNotIn(unk_id, token_ids_a)

        # Glossary B (homophone)
        engine_b = SuccessTTSEngine(
            profile="pc_16g",
            lazy_load=True,
            frontend_v2=True,
            glossary_path="glossary_b_homophone.yaml",
            pinyin_vocab_path=str(pinyin_vocab_path),
        )
        assert engine_b.frontend_adapter is not None
        engine_b.frontend_adapter.attach_model_components(sp_model=sp)

        prep_b = engine_b.prepare_cpu_inputs(
            text="GTA6里的FBI和<IAA|AY1 . EY1 . EY1>正在追踪目标",
            spk_audio_prompt="ref_hero.wav",
        )
        self.assertIn("吉梯诶六", prep_b["text"])
        self.assertIn("艾夫比艾", prep_b["text"])
        self.assertIn("I A A", prep_b["text"])
        self.assertGreaterEqual(len(prep_b["frontend_warnings"]), 1)
        token_ids_b = [sp.PieceToId(tok) for tok in prep_b["text_tokens"]]
        self.assertNotIn(unk_id, token_ids_b)

    def test_async_pipeline_stage1_runs_frontend_v2_natively(self) -> None:
        pinyin_vocab_path = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
        if not pinyin_vocab_path.is_file():
            self.skipTest(f"Local pinyin.vocab not available: {pinyin_vocab_path}")
        engine = SuccessTTSEngine(
            profile="pc_16g",
            lazy_load=True,
            frontend_v2=True,
            glossary_path="glossary_b_homophone.yaml",
            pinyin_vocab_path=str(pinyin_vocab_path),
        )
        observed_prepared: Dict[str, Dict[str, Any]] = {}

        def fake_gpu_backend(job: DubbingJob, prepared: Dict[str, Any]):
            observed_prepared[job.job_id] = prepared
            wave = np.zeros(int(DEFAULT_SAMPLING_RATE * 0.05), dtype=np.float32)
            return {"segments": [wave], "sampling_rate": DEFAULT_SAMPLING_RATE}

        jobs = [
            DubbingJob(
                job_id="j1",
                text="FBI已进入A1区，<行|HANG2>长请撤离",
                spk_audio_prompt="ref.wav",
            ),
            DubbingJob(
                job_id="j2",
                text="快<去|QU4>通知BOSS，MAIN频道保持静默",
                spk_audio_prompt="ref.wav",
            ),
        ]

        with AsyncDubbingPipeline(engine=engine, backend_fn=fake_gpu_backend) as pipe:
            outputs = pipe.run_batch(jobs)

        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0].save_evidence["policy_id"], SAVE_POLICY_ID)
        self.assertTrue(observed_prepared["j1"]["frontend_v2_normalized"])
        self.assertIn("艾夫比艾", observed_prepared["j1"]["text"])
        self.assertIn("A 一区", observed_prepared["j1"]["text"])
        self.assertIn("HANG2", observed_prepared["j1"]["text"])
        self.assertIn("QV4", observed_prepared["j2"]["text"])
        self.assertIn("BOSS", observed_prepared["j2"]["text"])
        self.assertIn("MAIN", observed_prepared["j2"]["text"])

    def test_server_cli_and_health_expose_frontend_v2_config(self) -> None:
        pinyin_vocab_path = _find_model_file("pinyin.vocab", "SUCCESSTTS_PINYIN_VOCAB_PATH")
        if not pinyin_vocab_path.is_file():
            self.skipTest(f"Local pinyin.vocab not available: {pinyin_vocab_path}")
        parser = server_mod.build_arg_parser()
        args = parser.parse_args(
            ["--profile", "pc_16g", "--frontend-v2", "--glossary-path", "glossary_b_homophone.yaml"]
        )
        self.assertTrue(args.frontend_v2)
        self.assertEqual(args.glossary_path, "glossary_b_homophone.yaml")

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = SuccessTTSEngine(
                profile="pc_16g",
                lazy_load=True,
                frontend_v2=True,
                glossary_path="glossary_b_homophone.yaml",
                pinyin_vocab_path=str(pinyin_vocab_path),
            )
            pipe = AsyncDubbingPipeline(
                engine=engine,
                backend_fn=lambda job, prep: np.zeros(1102, dtype=np.float32),
            )
            try:
                app = server_mod.create_app(profile="pc_16g", engine=engine, pipeline=pipe, data_root=tmpdir)
                self.assertTrue(app.state.successtts["frontend_v2"])
                self.assertEqual(
                    Path(app.state.successtts["glossary_path"]).name,
                    "glossary_b_homophone.yaml",
                )
            finally:
                pipe.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
