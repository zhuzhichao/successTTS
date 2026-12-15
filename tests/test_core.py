"""Offline unit tests for successTTS (zero GPU or model weights required)."""

from __future__ import annotations

import ast
import io
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from successtts import (
    DEFAULT_SAMPLING_RATE,
    PROFILES,
    SAVE_POLICY_ID,
    AsyncDubbingPipeline,
    DubbingJob,
    LRUTensorCache,
    SuccessTTSEngine,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
    get_profile,
    patch_cfm_solve_euler,
)
from successtts import server as server_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
NON_ENDORSEMENT_STATEMENT = (
    "该衍生品对原模型所作的任何改动与原模型原始权利人无关，"
    "原始权利人对该衍生品不背书、不担保、不承担责任"
)


class TestComplianceFiles(unittest.TestCase):
    def test_license_and_disclaimer_exist(self) -> None:
        for name in ("LICENSE", "LICENSE_ZH.txt", "DISCLAIMER", ".gitignore", "README.md", "pyproject.toml"):
            path = REPO_ROOT / name
            self.assertTrue(path.is_file(), f"Missing required repository file: {name}")
            self.assertGreater(path.stat().st_size, 0, f"File must not be empty: {name}")

    def test_readme_contains_clause_4_1_a_notice(self) -> None:
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(NON_ENDORSEMENT_STATEMENT, readme_text)
        for profile_name in ("pc_16g", "handheld_8g", "colab_l4_pytorch"):
            self.assertIn(profile_name, readme_text)


class TestHardwareProfiles(unittest.TestCase):
    def test_pc_16g_profile(self) -> None:
        p = get_profile("pc_16g")
        self.assertEqual(p.backend, "pytorch")
        self.assertFalse(p.use_fp16)
        self.assertFalse(p.s2mel_fp16)
        self.assertFalse(p.use_qwen_emo)
        self.assertEqual(p.num_beams, 1)
        self.assertEqual(p.cache_size, 64)
        self.assertEqual(p.recommended_workers, 1)
        self.assertEqual(p.prefetch_size, 8)
        self.assertEqual(p.micro_batch_size, 4)
        self.assertIsNone(p.max_chars)
        # Long line allowed on pc_16g
        p.validate_text("这是一段超过二十五个字的测试游戏角色长台词，用于在十六G显存桌面端进行验证。")

    def test_handheld_8g_profile_and_max_chars_override(self) -> None:
        p = get_profile("handheld_8g")
        self.assertEqual(p.backend, "pytorch")
        self.assertTrue(p.use_fp16)
        self.assertTrue(p.s2mel_fp16)
        self.assertFalse(p.use_qwen_emo)
        self.assertEqual(p.num_beams, 1)
        self.assertEqual(p.cache_size, 16)
        self.assertEqual(p.recommended_workers, 1)
        self.assertEqual(p.prefetch_size, 2)
        self.assertEqual(p.micro_batch_size, 1)
        self.assertIsNone(p.max_chars)

        # Long line is allowed by default on handheld_8g (scheduler prefers short lines; OOM falls back to PC)
        text_26 = "一二三四五六七八九十一二三四五六七八九十一二三四五六"
        self.assertEqual(len(text_26), 26)
        p.validate_text(text_26)

        # Explicit max_chars override still enforces length cap
        p_capped = p.with_overrides(max_chars=25)
        p_capped.validate_text(text_26[:25])
        with self.assertRaises(ValueError):
            p_capped.validate_text(text_26)

        # Empty text should fail
        with self.assertRaises(ValueError):
            p.validate_text("   ")

    def test_colab_l4_pytorch_profile(self) -> None:
        p = get_profile("colab_l4_pytorch")
        self.assertEqual(p.backend, "pytorch")
        self.assertTrue(p.use_fp16)
        self.assertTrue(p.s2mel_fp16)
        self.assertEqual(p.num_beams, 1)
        self.assertEqual(p.cache_size, 64)
        self.assertEqual(p.micro_batch_size, 1)
        self.assertEqual(p.prefetch_size, 8)

    def test_unknown_profile_raises(self) -> None:
        with self.assertRaises(KeyError):
            get_profile("nonexistent_gpu")
        self.assertEqual(set(PROFILES.keys()), {"pc_16g", "handheld_8g", "colab_l4_fp32", "colab_l4_pytorch"})


class TestEngineUtilities(unittest.TestCase):
    def test_lru_cache_eviction_and_detach(self) -> None:
        class DummyTensor:
            def __init__(self, val: int, detached: bool = False) -> None:
                self.val = val
                self.detached = detached

            def detach(self) -> "DummyTensor":
                return DummyTensor(self.val, detached=True)

        cache = LRUTensorCache(maxsize=2)
        v1 = cache.put("a", DummyTensor(1))
        self.assertTrue(v1.detached)
        cache.put("b", DummyTensor(2))
        self.assertEqual(cache.get("a").val, 1)  # 'a' is now MRU
        cache.put("c", DummyTensor(3))  # evicts 'b'
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a").val, 1)
        self.assertEqual(cache.get("c").val, 3)
        stats = cache.stats()
        self.assertEqual(stats["evictions"], 1)
        self.assertEqual(stats["hits"], 3)
        self.assertEqual(stats["misses"], 1)

    def test_emo_equals_spk_reuses_spk_emb(self) -> None:
        engine = SuccessTTSEngine(profile="pc_16g", lazy_load=True)
        sentinel_emb = object()

        # Case 1: emo_audio_prompt is None -> reuses spk_cond_emb without touching model
        emb, reused = engine._get_or_compute_emo_cond("/tmp/hero.wav", None, sentinel_emb)
        self.assertIs(emb, sentinel_emb)
        self.assertTrue(reused)

        # Case 2: emo_audio_prompt == spk_audio_prompt -> reuses spk_cond_emb without calling get_emb
        emb2, reused2 = engine._get_or_compute_emo_cond("/tmp/hero.wav", "/tmp/hero.wav", sentinel_emb)
        self.assertIs(emb2, sentinel_emb)
        self.assertTrue(reused2)

    def test_pre_pcm_peak_limit_v2_and_wav_encoding(self) -> None:
        # Exceeding 0.89 peak must be scaled down to <= 0.89
        hot_wave = np.linspace(-1.4, 1.4, 2205, dtype=np.float32)
        pcm16, evidence = apply_pre_pcm_peak_limit_v2([hot_wave], sampling_rate=DEFAULT_SAMPLING_RATE)
        self.assertEqual(evidence["policy_id"], SAVE_POLICY_ID)
        self.assertLessEqual(evidence["saved_pcm_peak_float"], 0.89)
        self.assertLess(evidence["applied_gain"], 1.0)
        self.assertEqual(evidence["frames"], 2205)

        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=DEFAULT_SAMPLING_RATE)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), DEFAULT_SAMPLING_RATE)
            self.assertEqual(wf.getnframes(), 2205)

    def test_patch_cfm_solve_euler_hoists_constants(self) -> None:
        import torch

        class FakeCFM:
            zero_prompt_speech_token = False

            def __init__(self) -> None:
                self.prompt_ids = []

            def estimator(self, x, prompt_x, x_lens, t, style, mu):
                self.prompt_ids.append(id(prompt_x))
                return torch.zeros_like(x)

            def solve_euler(self, x, x_lens, prompt, mu, style, f0, t_span, inference_cfg_rate=0.5):
                raise NotImplementedError

        cfm = FakeCFM()
        self.assertTrue(patch_cfm_solve_euler(cfm))
        x = torch.randn(1, 4, 10)
        prompt = torch.randn(1, 4, 3)
        mu = torch.randn(1, 10, 8)
        style = torch.randn(1, 6)
        t_span = torch.linspace(0, 1, 6)
        out = cfm.solve_euler(x, torch.tensor([10]), prompt, mu, style, None, t_span, inference_cfg_rate=0.7)
        self.assertEqual(out.shape, (1, 4, 10))
        # Constant stacked_prompt_x was allocated once outside the 5-step loop
        self.assertEqual(len(cfm.prompt_ids), 5)
        self.assertEqual(len(set(cfm.prompt_ids)), 1)


class TestAsyncDubbingPipeline(unittest.TestCase):
    def test_30_item_concurrent_batch_overlap_and_gpu_exclusivity(self) -> None:
        num_items = 30
        t_prefetch = 0.015
        t_gpu = 0.015
        t_encode = 0.008

        active_gpu = 0
        max_concurrent_gpu = 0
        gpu_lock_check = threading.Lock()
        gpu_thread_ids = set()

        def mock_prefetch(job: DubbingJob):
            time.sleep(t_prefetch)
            return {"text": job.text, "prefetched_id": job.job_id}

        def mock_gpu_backend(job: DubbingJob, prepared):
            nonlocal active_gpu, max_concurrent_gpu
            with gpu_lock_check:
                active_gpu += 1
                max_concurrent_gpu = max(max_concurrent_gpu, active_gpu)
                gpu_thread_ids.add(threading.get_ident())
            try:
                time.sleep(t_gpu)
                # Generate deterministic short waveform scaled by job index
                freq = 220.0 + float(job.seed) * 5.0
                t = np.linspace(0.0, 0.05, int(DEFAULT_SAMPLING_RATE * 0.05), dtype=np.float32)
                seg = 0.95 * np.sin(2.0 * np.pi * freq * t).astype(np.float32)
                return {"segments": [seg], "sampling_rate": DEFAULT_SAMPLING_RATE}
            finally:
                with gpu_lock_check:
                    active_gpu -= 1

        def mock_encode(job: DubbingJob, raw_result):
            time.sleep(t_encode)
            pcm16, evidence = apply_pre_pcm_peak_limit_v2(
                raw_result["segments"], sampling_rate=raw_result["sampling_rate"]
            )
            wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=raw_result["sampling_rate"])
            duration = pcm16.shape[0] / float(raw_result["sampling_rate"])
            return wav_bytes, raw_result["sampling_rate"], duration, evidence

        with tempfile.TemporaryDirectory() as tmpdir:
            jobs = [
                DubbingJob(
                    job_id=f"line_{i:03d}",
                    text=f"台词测试编号 {i}",
                    spk_audio_prompt="ref.wav",
                    seed=i,
                    output_path=str(Path(tmpdir) / f"line_{i:03d}.wav") if i % 10 == 0 else None,
                )
                for i in range(num_items)
            ]

            t0 = time.perf_counter()
            with AsyncDubbingPipeline(
                profile="pc_16g",
                prefetch_size=6,
                output_queue_size=6,
                prefetch_workers=4,
                encode_workers=2,
                prefetch_fn=mock_prefetch,
                backend_fn=mock_gpu_backend,
                encode_fn=mock_encode,
            ) as pipe:
                outputs = pipe.run_batch(jobs)
            elapsed = time.perf_counter() - t0

            # 1. All 30 items completed in exact input order
            self.assertEqual(len(outputs), num_items)
            for i, out in enumerate(outputs):
                self.assertEqual(out.job_id, f"line_{i:03d}")
                self.assertEqual(out.seed, i)
                self.assertGreater(len(out.wav_bytes), 44)
                self.assertEqual(out.save_evidence["policy_id"], SAVE_POLICY_ID)
                self.assertLessEqual(out.save_evidence["saved_pcm_peak_float"], 0.89)
                if i % 10 == 0:
                    self.assertIsNotNone(out.output_path)
                    self.assertTrue(Path(out.output_path).is_file())

            # 2. Strict single-threaded GPU exclusivity
            self.assertEqual(max_concurrent_gpu, 1)
            self.assertEqual(len(gpu_thread_ids), 1)

            # 3. Genuine overlap: wall-clock must be significantly lower than serial sum
            serial_sum = num_items * (t_prefetch + t_gpu + t_encode)
            self.assertLess(
                elapsed,
                serial_sum * 0.65,
                f"Expected pipeline overlap (< {serial_sum * 0.65:.3f}s), got {elapsed:.3f}s (serial={serial_sum:.3f}s)",
            )

    def test_exception_propagation_and_graceful_shutdown(self) -> None:
        def flaky_prefetch(job: DubbingJob):
            if job.job_id == "fail_stage1":
                raise ValueError("stage1 bad input")
            return {"text": job.text}

        def flaky_gpu(job: DubbingJob, _prepared):
            if job.job_id == "fail_stage2":
                raise RuntimeError("stage2 gpu error")
            return np.zeros(1102, dtype=np.float32)

        def flaky_encode(job: DubbingJob, raw):
            if job.job_id == "fail_stage3":
                raise IOError("stage3 encode error")
            pcm16, ev = apply_pre_pcm_peak_limit_v2([raw], sampling_rate=DEFAULT_SAMPLING_RATE)
            return encode_pcm16_wav_bytes(pcm16), DEFAULT_SAMPLING_RATE, 0.05, ev

        pipe = AsyncDubbingPipeline(
            profile="pc_16g",
            prefetch_fn=flaky_prefetch,
            backend_fn=flaky_gpu,
            encode_fn=flaky_encode,
        )
        try:
            f1 = pipe.submit(DubbingJob(job_id="fail_stage1", text="a", spk_audio_prompt="r.wav"))
            f2 = pipe.submit(DubbingJob(job_id="fail_stage2", text="b", spk_audio_prompt="r.wav"))
            f3 = pipe.submit(DubbingJob(job_id="fail_stage3", text="c", spk_audio_prompt="r.wav"))
            f_ok = pipe.submit(DubbingJob(job_id="ok_after_errors", text="d", spk_audio_prompt="r.wav"))

            with self.assertRaisesRegex(ValueError, "stage1 bad input"):
                f1.result(timeout=5)
            with self.assertRaisesRegex(RuntimeError, "stage2 gpu error"):
                f2.result(timeout=5)
            with self.assertRaisesRegex(IOError, "stage3 encode error"):
                f3.result(timeout=5)

            ok_out = f_ok.result(timeout=5)
            self.assertEqual(ok_out.job_id, "ok_after_errors")
            self.assertGreater(len(ok_out.wav_bytes), 44)
        finally:
            pipe.shutdown(wait=True)
            # Idempotent second shutdown must not hang or raise
            pipe.shutdown(wait=True)

        # Post-shutdown submit must raise RuntimeError
        with self.assertRaises(RuntimeError):
            pipe.submit(DubbingJob(job_id="after_close", text="e", spk_audio_prompt="r.wav"))


class TestServerModule(unittest.TestCase):
    def test_server_syntax_cli_and_route_registration(self) -> None:
        server_path = REPO_ROOT / "successtts" / "server.py"
        ast.parse(server_path.read_text(encoding="utf-8"), filename=str(server_path))

        parser = server_mod.build_arg_parser()
        args = parser.parse_args(["--profile", "handheld_8g", "--port", "9001"])
        self.assertEqual(args.profile, "handheld_8g")
        self.assertEqual(args.port, 9001)

        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = AsyncDubbingPipeline(
                profile="handheld_8g",
                backend_fn=lambda job, prep: np.zeros(1102, dtype=np.float32),
            )
            try:
                app = server_mod.create_app(profile="handheld_8g", pipeline=pipe, data_root=tmpdir)
                routes = {route.path for route in app.routes}
                for expected in ("/health", "/v1/upload_audio", "/v2/synthesize", "/v3/synthesize", "/v4/batch"):
                    self.assertIn(expected, routes, f"Missing route: {expected}")
            finally:
                pipe.shutdown(wait=True)

    def test_colab_l4_fp32_profile_and_model_kwargs(self):
        from successtts.engine import SuccessTTSEngine
        from successtts.profiles import get_profile

        prof = get_profile("colab_l4_fp32")
        self.assertFalse(prof.use_fp16)
        self.assertFalse(prof.s2mel_fp16)
        self.assertEqual(prof.micro_batch_size, 4)

        aux = {"w2v_bert": "/tmp/w2v", "bigvgan": "/tmp/bigvgan"}
        eng = SuccessTTSEngine(
            profile="handheld_8g",
            lazy_load=True,
            model_kwargs={"aux_paths": aux},
        )
        self.assertEqual(eng.model_kwargs, {"aux_paths": aux})
        self.assertTrue(eng.actual_use_fp16)
        self.assertTrue(eng.actual_s2mel_fp16)

        # When a loaded model overrides use_fp16=False (e.g. MPS/CPU fallback), report actual model precision.
        class _FakeModel:
            def __init__(self, use_fp16):
                self.use_fp16 = use_fp16

        eng.model = _FakeModel(use_fp16=False)
        self.assertFalse(eng.actual_use_fp16)
        self.assertFalse(eng.actual_s2mel_fp16)
        eng.model = _FakeModel(use_fp16=True)
        self.assertTrue(eng.actual_use_fp16)
        self.assertTrue(eng.actual_s2mel_fp16)

        with self.assertRaises(ValueError):
            SuccessTTSEngine(
                profile="pc_16g",
                lazy_load=True,
                model_kwargs={"use_fp16": True},
            )
        with self.assertRaises(ValueError):
            SuccessTTSEngine(
                profile="pc_16g",
                lazy_load=True,
                model_kwargs={"use_accel": True},
            )


if __name__ == "__main__":
    unittest.main()
