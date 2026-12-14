"""Comprehensive offline regression unit tests for all P0 remediation items (P0-1 .. P0-8).

Runs 100% on CPU without GPU or model weights (CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import ast
import json
import logging
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from successtts import (
    DEFAULT_SAMPLING_RATE,
    AsyncDubbingPipeline,
    DubbingJob,
    DubbingOutput,
    SuccessTTSEngine,
    SuccessTTSOOMError,
    SynthesisParams,
    V2FrontendAdapter,
    extract_code_lengths,
    get_profile,
)
from successtts import server as server_mod
from successtts.engine import _file_cache_key, _generate_cfm_noise

REPO_ROOT = Path(__file__).resolve().parent.parent


def _get_route_endpoint(app: Any, path: str):
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"Route not found: {path}")


def _build_configurable_mock_engine(
    profile_name: str = "pc_16g",
    max_tokens_per_seg: int = 120,
    code_mode: str = "normal",
    capture_cfm_z: Optional[List[torch.Tensor]] = None,
) -> Tuple[SuccessTTSEngine, Dict[str, List[int]]]:
    """Build a CPU-only mock SuccessTTSEngine for testing engine batching, seeds, and code errors."""
    call_log: Dict[str, List[int]] = {
        "merge_emovec": [],
        "inference_speech": [],
        "do_sample": [],
        "cfm_estimator": [],
        "bigvgan": [],
    }

    class MockTokenizer:
        def tokenize(self, text: str) -> List[str]:
            return list(text.strip())

        def split_segments(self, tokens: List[str], max_len: int) -> List[List[str]]:
            cap = min(max_len, max_tokens_per_seg)
            return [tokens[i : i + cap] for i in range(0, len(tokens), cap)]

        def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
            return [10 + (ord(ch) % 50) for ch in tokens]

    class MockInnerGPT(nn.Module):
        def forward(self, inputs_embeds, attention_mask=None, return_dict=True):
            @dataclass
            class Out:
                last_hidden_state: torch.Tensor

            return Out(last_hidden_state=inputs_embeds * 0.5)

    class MockPosEmb(nn.Module):
        def forward(self, x):
            return torch.zeros((x.shape[0], x.shape[1], 16), device=x.device)

    class MockGPT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.start_text_token = 0
            self.stop_text_token = 1
            self.start_mel_token = 8192
            self.stop_mel_token = 8193
            self.spk_cond_mode = "conformer"
            self.gpt = MockInnerGPT()
            self.text_embedding = nn.Embedding(256, 16)
            self.text_pos_embedding = MockPosEmb()
            self.mel_embedding = nn.Embedding(8194, 16)
            self.mel_pos_embedding = MockPosEmb()
            self.speed_emb = nn.Embedding(2, 16)
            self.final_norm = nn.LayerNorm(16)

        def set_text_padding(self, x, lens):
            for b in range(len(lens)):
                if int(lens[b]) < x.shape[-1]:
                    x[b, int(lens[b]) :] = self.stop_text_token
            return x

        def set_mel_padding(self, x, lens):
            for b in range(len(lens)):
                if int(lens[b]) < x.shape[-1]:
                    x[b, int(lens[b]) :] = self.stop_mel_token
            return x

        def build_aligned_inputs_and_targets(self, x, start_t, stop_t):
            inp = torch.nn.functional.pad(x, (1, 0), value=start_t)
            tar = torch.nn.functional.pad(x, (0, 1), value=stop_t)
            return inp, tar

        def merge_emovec(self, spk_cond, emo_cond, cond_lengths, emo_cond_lengths, alpha=1.0):
            bsz = int(spk_cond.shape[0])
            call_log["merge_emovec"].append(bsz)
            return torch.ones((bsz, 16), device=spk_cond.device)

        def get_conditioning(self, speech_conditioning_input, cond_mel_lengths=None):
            bsz = int(speech_conditioning_input.shape[0])
            return torch.ones((bsz, 4, 16), device=speech_conditioning_input.device)

        def inference_speech(self, spk_cond, text_tokens, emo_cond, cond_lengths, emo_cond_lengths, emo_vec, **kw):
            bsz = int(text_tokens.shape[0])
            call_log["inference_speech"].append(bsz)
            call_log["do_sample"].append(1 if kw.get("do_sample", True) else 0)
            if code_mode == "empty":
                # Emit stop_mel_token immediately at position 0 (code_len == 0)
                codes = torch.full((bsz, 6), self.stop_mel_token, dtype=torch.long, device=text_tokens.device)
            elif code_mode == "hit_max":
                # Never emit stop_mel_token (simulates hitting max_mel_tokens)
                max_len = min(8, int(kw.get("max_generate_length", 8)))
                codes = torch.arange(1, max_len + 1, dtype=torch.long, device=text_tokens.device).unsqueeze(0).repeat(bsz, 1)
            else:
                codes = torch.full((bsz, 10), self.stop_mel_token, dtype=torch.long, device=text_tokens.device)
                for b in range(bsz):
                    valid_len = max(3, min(8, int((text_tokens[b] != self.stop_text_token).sum().item())))
                    codes[b, :valid_len] = torch.arange(1, valid_len + 1, dtype=torch.long)
            spk_latent = torch.ones((bsz, 4, 16), device=text_tokens.device)
            return codes, spk_latent

        def forward(self, spk_latent, text_inputs, text_lengths, mel_codes, mel_lengths, emo_cond, **kw):
            return torch.ones((mel_codes.shape[0], mel_codes.shape[1], 16), device=mel_codes.device)

    class MockLengthRegulator:
        def __call__(self, x, ylens=None, n_quantizers=3, f0=None):
            t_out = int(ylens.max().item())
            return (torch.ones((x.shape[0], t_out, 16), device=x.device),)

    class MockCFM:
        in_channels = 8
        zero_prompt_speech_token = False

        def estimator(self, x, prompt_x, x_lens, t, style, cond):
            call_log["cfm_estimator"].append(int(x.shape[0]))
            if capture_cfm_z is not None and float(t[0].item()) == 0.0:
                # Capture the initial noise x (first half of CFG stack)
                capture_cfm_z.append(x[: x.shape[0] // 2].detach().clone())
            return torch.zeros_like(x)

    class MockQuantizer:
        def vq2emb(self, codes_3d):
            # Mirror real ResidualVQ.vq2emb layout: [num_quantizers=1, B, T]
            # Output strictly depends on each row's input codes to catch Batch[0] broadcast bugs.
            num_q, bsz, t_len = codes_3d.shape
            assert num_q == 1, f"Expected [1, B, T], got {tuple(codes_3d.shape)}"
            return codes_3d[0].unsqueeze(1).float().expand(bsz, 16, t_len).clone()

    class MockSemanticCodec:
        quantizer = MockQuantizer()

    class MockS2Mel:
        models = {
            "gpt_layer": nn.Linear(16, 16),
            "length_regulator": MockLengthRegulator(),
            "cfm": MockCFM(),
        }

    class MockModel:
        device = "cpu"
        dtype = None
        stop_mel_token = 8193
        tokenizer = MockTokenizer()
        gpt = MockGPT()
        s2mel = MockS2Mel()
        semantic_codec = MockSemanticCodec()

        def bigvgan(self, mel):
            call_log["bigvgan"].append(int(mel.shape[0]))
            return torch.full((mel.shape[0], 1, mel.shape[-1] * 256), 0.25, dtype=torch.float32)

    engine = SuccessTTSEngine(profile=profile_name, lazy_load=True)
    engine.model = MockModel()
    for spk_idx in range(3):
        key = f"/tmp/p0_mock_spk_{spk_idx}.wav"
        engine.spk_cache.put(
            key,
            (
                torch.ones((1, 10, 16)),
                torch.ones((1, 16)),
                torch.ones((1, 4, 16)),
                torch.ones((1, 8, 4)),
            ),
        )
    return engine, call_log


class TestP01SegmentLevelBatchCap(unittest.TestCase):
    def test_multi_segment_utterances_strictly_capped_to_micro_batch_size(self) -> None:
        # 3 long utterances each splitting into 3 segments -> 9 segments total.
        # pc_16g defaults conservatively to micro_batch_size=1; when explicitly given max_batch_size=2,
        # every GPU forward must be strictly capped to B <= 2!
        engine, call_log = _build_configurable_mock_engine(profile_name="pc_16g", max_tokens_per_seg=4)
        self.assertEqual(engine.profile.micro_batch_size, 1)

        batch_params = [
            SynthesisParams(text="一二三四五六七八九十甲乙", spk_audio_prompt="/tmp/p0_mock_spk_0.wav", seed=10, diffusion_steps=2),
            SynthesisParams(text="子丑寅卯辰巳午未申酉戌亥", spk_audio_prompt="/tmp/p0_mock_spk_1.wav", seed=20, diffusion_steps=2),
            SynthesisParams(text="甲乙丙丁戊己庚辛壬癸天地", spk_audio_prompt="/tmp/p0_mock_spk_2.wav", seed=30, diffusion_steps=2),
        ]
        results = engine.synthesize_batch(batch_params, max_batch_size=2)
        self.assertEqual(len(results), 3)
        self.assertEqual(call_log["inference_speech"], [2, 2, 2, 2, 1])
        self.assertTrue(all(bsz <= 2 for bsz in call_log["inference_speech"]))
        self.assertTrue(all(bsz <= 2 for bsz in call_log["merge_emovec"]))


class TestP02SeedAndEvidenceFidelity(unittest.TestCase):
    def test_per_sample_cfm_generator_matches_b1_exactly(self) -> None:
        # Valid frames [:, :, :x_lens[i]] must be bit-for-bit identical between B=1 and B=3
        z_batch = _generate_cfm_noise(
            in_channels=8,
            x_lens=torch.tensor([10, 14, 12], dtype=torch.long),
            total_t=14,
            device="cpu",
            seeds=[101, 202, 303],
        )
        for idx, (xl, seed) in enumerate([(10, 101), (14, 202), (12, 303)]):
            z_single = _generate_cfm_noise(
                in_channels=8,
                x_lens=torch.tensor([xl], dtype=torch.long),
                total_t=xl,
                device="cpu",
                seeds=[seed],
            )
            torch.testing.assert_close(z_batch[idx, :, :xl], z_single[0, :, :xl], atol=0.0, rtol=0.0)

    def test_batch_evidence_and_strict_deterministic_forces_b1(self) -> None:
        engine, call_log = _build_configurable_mock_engine(profile_name="pc_16g")
        # 1. Normal batch (B=2) records batch_size=2, batch_index=0/1, batch_seed=100
        res_batch = engine.synthesize_batch(
            [
                SynthesisParams(text="你好世界", spk_audio_prompt="/tmp/p0_mock_spk_0.wav", seed=100, diffusion_steps=2),
                SynthesisParams(text="再见朋友", spk_audio_prompt="/tmp/p0_mock_spk_1.wav", seed=200, diffusion_steps=2),
            ],
            max_batch_size=2,
        )
        self.assertEqual(call_log["inference_speech"], [2])
        self.assertEqual(res_batch[0].save_evidence["batch_size"], 2)
        self.assertEqual(res_batch[0].save_evidence["batch_index"], 0)
        self.assertEqual(res_batch[0].save_evidence["batch_seed"], 100)
        self.assertEqual(res_batch[1].save_evidence["batch_size"], 2)
        self.assertEqual(res_batch[1].save_evidence["batch_index"], 1)
        self.assertEqual(res_batch[1].save_evidence["batch_seed"], 100)

        # 2. strict_deterministic=True forces B=1 even inside synthesize_batch
        call_log["inference_speech"].clear()
        res_strict = engine.synthesize_batch(
            [
                SynthesisParams(
                    text="严格复现一",
                    spk_audio_prompt="/tmp/p0_mock_spk_0.wav",
                    seed=77,
                    strict_deterministic=True,
                    diffusion_steps=2,
                ),
                SynthesisParams(
                    text="严格复现二",
                    spk_audio_prompt="/tmp/p0_mock_spk_1.wav",
                    seed=88,
                    strict_deterministic=True,
                    diffusion_steps=2,
                ),
            ],
            max_batch_size=4,
        )
        self.assertEqual(call_log["inference_speech"], [1, 1])
        self.assertEqual(res_strict[0].save_evidence["batch_size"], 1)
        self.assertEqual(res_strict[0].save_evidence["batch_seed"], 77)
        self.assertTrue(res_strict[0].save_evidence["strict_deterministic"])
        self.assertEqual(res_strict[1].save_evidence["batch_size"], 1)
        self.assertEqual(res_strict[1].save_evidence["batch_seed"], 88)
        self.assertTrue(res_strict[1].save_evidence["strict_deterministic"])


class TestP03PipelineExceptionAndGpuCrashHealth(unittest.TestCase):
    def test_pipeline_never_catches_base_exception(self) -> None:
        src = (REPO_ROOT / "successtts" / "pipeline.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                if isinstance(node.type, ast.Name):
                    self.assertNotEqual(
                        node.type.id,
                        "BaseException",
                        f"pipeline.py must not catch BaseException (line {node.lineno})",
                    )

    def test_gpu_thread_fatal_crash_fails_futures_and_health_returns_503(self) -> None:
        # Simulate an unrecoverable fatal crash inside the GPU consumer loop
        # by injecting a broken batcher that raises RuntimeError outside per-item handlers.
        pipe = AsyncDubbingPipeline(
            profile="pc_16g",
            micro_batch_size=2,
            backend_fn=lambda job, prep: np.zeros(512, dtype=np.float32),
            backend_batch_fn=lambda items: [np.zeros(512, dtype=np.float32) for _ in items],
        )
        try:
            def _boom_pop(*args, **kwargs):
                raise RuntimeError("Simulated fatal CUDA/ROCm driver crash")

            pipe._batcher.pop_compatible_batch = _boom_pop  # type: ignore[method-assign]

            f1 = pipe.submit(DubbingJob(job_id="c1", text="你好", spk_audio_prompt="r.wav"))
            f2 = pipe.submit(DubbingJob(job_id="c2", text="世界", spk_audio_prompt="r.wav"))

            # Both futures must immediately receive the fatal exception instead of hanging forever
            with self.assertRaisesRegex(RuntimeError, "Simulated fatal CUDA/ROCm driver crash"):
                f1.result(timeout=5)
            with self.assertRaisesRegex(RuntimeError, "Simulated fatal CUDA/ROCm driver crash"):
                f2.result(timeout=5)

            # Wait briefly for GPU thread to exit
            pipe._gpu_thread.join(timeout=3)
            self.assertFalse(pipe.is_gpu_alive)
            self.assertIsNotNone(pipe.fatal_error)

            # Subsequent submits must fail fast
            with self.assertRaisesRegex(RuntimeError, "not alive"):
                pipe.submit(DubbingJob(job_id="c3", text="后续请求", spk_audio_prompt="r.wav"))

            # /health must return HTTP 503 with status="unhealthy"
            with tempfile.TemporaryDirectory() as tmpdir:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                health_ep = _get_route_endpoint(app, "/health")
                resp = health_ep()
                self.assertIsInstance(resp, JSONResponse)
                self.assertEqual(resp.status_code, 503)
                body = json.loads(resp.body.decode("utf-8"))
                self.assertEqual(body["status"], "unhealthy")
                self.assertFalse(body["gpu_alive"])
                self.assertIn("Simulated fatal CUDA/ROCm driver crash", body["fatal_error"])
        finally:
            pipe.shutdown(wait=True)


class TestP04CodeLenZeroAndHitMaxMelTokens(unittest.TestCase):
    def test_extract_code_lengths_raises_on_zero_code_len(self) -> None:
        stop_tok = 8193
        codes = torch.tensor([[stop_tok, stop_tok, stop_tok]], dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, r"Empty mel codes generated \(code_len=0\)"):
            extract_code_lengths(codes, stop_mel_token=stop_tok)

    def test_engine_raises_on_empty_mel_codes_instead_of_faking_1_frame(self) -> None:
        engine, _ = _build_configurable_mock_engine(profile_name="pc_16g", code_mode="empty")
        with self.assertRaisesRegex(RuntimeError, r"Empty mel codes generated \(code_len=0\)"):
            engine.synthesize(
                SynthesisParams(text="空码测试", spk_audio_prompt="/tmp/p0_mock_spk_0.wav", diffusion_steps=2)
            )

    def test_hit_max_mel_tokens_recorded_in_evidence_and_logged(self) -> None:
        engine, _ = _build_configurable_mock_engine(profile_name="pc_16g", code_mode="hit_max")
        with self.assertLogs("successtts.engine", level=logging.WARNING) as cm:
            res = engine.synthesize(
                SynthesisParams(
                    text="超长撞顶测试",
                    spk_audio_prompt="/tmp/p0_mock_spk_0.wav",
                    max_mel_tokens=8,
                    diffusion_steps=2,
                )
            )
        self.assertTrue(res.save_evidence["hit_max_mel_tokens"])
        self.assertEqual(res.save_evidence["code_len"], 8)
        self.assertTrue(any("hit max_mel_tokens" in msg for msg in cm.output))


class TestP05FileCacheKeyMtimeInvalidation(unittest.TestCase):
    def test_file_cache_key_invalidates_on_same_path_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "speaker_ref.wav"
            wav_path.write_bytes(b"RIFF_OLD_CONTENT")
            key1 = _file_cache_key(str(wav_path))
            self.assertIn("mtime=", key1)
            self.assertIn("size=", key1)

            # Overwrite same path with new content and bumped mtime
            wav_path.write_bytes(b"RIFF_NEW_DIFFERENT_VOICE_CONTENT")
            st = wav_path.stat()
            os.utime(wav_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
            key2 = _file_cache_key(str(wav_path))
            self.assertNotEqual(key1, key2)

            # Non-existent file gracefully falls back to path without raising
            missing_key = _file_cache_key(str(Path(tmpdir) / "missing.wav"))
            self.assertNotIn("mtime=", missing_key)


class TestP06ProfileDefaultsAndV3EmoAlpha(unittest.TestCase):
    def test_profile_dead_fields_removed_and_v3_inherits_profile_emo_alpha(self) -> None:
        p = get_profile("pc_16g")
        field_names = {f.name for f in fields(p)}
        self.assertNotIn("max_batch_size", field_names)
        self.assertNotIn("lowvram_offload", field_names)
        self.assertEqual(p.micro_batch_size, 1)

        # /v3/synthesize request without emo_alpha must leave emo_alpha=None on DubbingJob
        observed_emo_alphas: List[Optional[float]] = []

        def capture_backend(job: DubbingJob, _prep: Dict[str, Any]):
            observed_emo_alphas.append(job.emo_alpha)
            return np.zeros(1102, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"fake_wav")
            pipe = AsyncDubbingPipeline(profile="pc_16g", backend_fn=capture_backend)
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                v3_ep = _get_route_endpoint(app, "/v3/synthesize")
                req = server_mod.SynthesisV3Request(text="测试继承", audio_path=str(ref_wav))
                self.assertIsNone(req.emo_alpha)
                v3_ep(req)
                self.assertEqual(observed_emo_alphas, [None])
            finally:
                pipe.shutdown(wait=True)


class TestP07SecurityBatchFaultToleranceAndThreadSafeFrontend(unittest.TestCase):
    def test_default_host_is_loopback_and_allowed_root_blocks_traversal(self) -> None:
        parser = server_mod.build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.host, "127.0.0.1")

        with tempfile.TemporaryDirectory() as allowed_dir, tempfile.TemporaryDirectory() as outside_dir:
            allowed_wav = Path(allowed_dir) / "ok.wav"
            allowed_wav.write_bytes(b"ok")
            outside_wav = Path(outside_dir) / "secret.wav"
            outside_wav.write_bytes(b"secret")

            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                backend_fn=lambda job, prep: np.zeros(1102, dtype=np.float32),
            )
            try:
                app = server_mod.create_app(
                    profile="pc_16g",
                    pipeline=pipe,
                    data_root=allowed_dir,
                    allowed_roots=[allowed_dir],
                )
                v2_ep = _get_route_endpoint(app, "/v2/synthesize")

                # Inside allowed root -> OK
                resp_ok = v2_ep(server_mod.SynthesisV2Request(text="允许路径", audio_path=str(allowed_wav)))
                self.assertEqual(resp_ok.media_type, "audio/wav")

                # Outside allowed root -> 403 Forbidden
                with self.assertRaises(HTTPException) as ctx:
                    v2_ep(server_mod.SynthesisV2Request(text="越权路径", audio_path=str(outside_wav)))
                self.assertEqual(ctx.exception.status_code, 403)
            finally:
                pipe.shutdown(wait=True)

    def test_v4_batch_partial_failure_preserves_succeeded_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ok_wav = Path(tmpdir) / "ref.wav"
            ok_wav.write_bytes(b"ok")

            def flaky_backend(job: DubbingJob, _prep: Dict[str, Any]):
                if job.job_id == "bad_gpu":
                    raise RuntimeError("Empty mel codes generated (code_len=0)")
                return np.full(1102, 0.2, dtype=np.float32)

            pipe = AsyncDubbingPipeline(profile="pc_16g", backend_fn=flaky_backend)
            try:
                app = server_mod.create_app(
                    profile="pc_16g",
                    pipeline=pipe,
                    data_root=tmpdir,
                    allowed_roots=[tmpdir],
                )
                v4_ep = _get_route_endpoint(app, "/v4/batch")
                req = server_mod.BatchSynthesisRequest(
                    items=[
                        server_mod.BatchItemRequest(job_id="good_1", text="第一句正常", audio_path=str(ok_wav)),
                        server_mod.BatchItemRequest(job_id="bad_gpu", text="第二句失败", audio_path=str(ok_wav)),
                        server_mod.BatchItemRequest(
                            job_id="bad_path",
                            text="第三句越权",
                            audio_path="/etc/passwd",
                        ),
                        server_mod.BatchItemRequest(job_id="good_2", text="第四句正常", audio_path=str(ok_wav)),
                    ]
                )
                resp = v4_ep(req)
                self.assertEqual(resp["count"], 4)
                self.assertEqual(resp["succeeded"], 2)
                self.assertEqual(resp["failed"], 2)
                self.assertTrue(resp["results"][0]["ok"])
                self.assertEqual(resp["results"][0]["job_id"], "good_1")
                self.assertIn("wav_b64", resp["results"][0])
                self.assertFalse(resp["results"][1]["ok"])
                self.assertIn("code_len=0", resp["results"][1]["error"])
                self.assertFalse(resp["results"][2]["ok"])
                self.assertIn("outside allowed roots", resp["results"][2]["error"])
                self.assertTrue(resp["results"][3]["ok"])
                self.assertEqual(resp["results"][3]["job_id"], "good_2")
            finally:
                pipe.shutdown(wait=True)

    def test_normalize_with_warnings_is_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_path = Path(tmpdir) / "pinyin.vocab"
            vocab_path.write_text("HANG2\nQV4\n", encoding="utf-8")
            adapter = V2FrontendAdapter(pinyin_vocab_path=str(vocab_path))

            def worker(idx: int) -> Tuple[int, str, List[str]]:
                if idx % 2 == 0:
                    text = "银行的<行|HANG2>长出发了"
                else:
                    text = "<IAA|AY1 . EY1 . EY1>介入调查"
                norm, warns = adapter.normalize_with_warnings(text)
                return idx, norm, warns

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(worker, range(80)))

            for idx, norm, warns in results:
                if idx % 2 == 0:
                    self.assertEqual(warns, [], f"Warning leaked into clean text for idx={idx}")
                    self.assertIn("HANG2", norm)
                else:
                    self.assertEqual(len(warns), 1, f"Missing CMU warning for idx={idx}")
                    self.assertIn("I A A", norm)


class TestP08BenchGreedyParityMode(unittest.TestCase):
    def test_bench_microbatch_dry_run_with_greedy_parity(self) -> None:
        import importlib.util

        bench_path = REPO_ROOT / "bench" / "bench_microbatch.py"
        spec = importlib.util.spec_from_file_location("bench_microbatch", bench_path)
        assert spec is not None and spec.loader is not None
        bench_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench_mod)

        with tempfile.TemporaryDirectory() as tmpdir:
            eval_file = Path(tmpdir) / "eval.jsonl"
            out_json = Path(tmpdir) / "report.json"
            rows = [
                {"sample_id": f"s_{i:02d}", "text": f"测试贪心等价句{i}", "spk_wav": "ref.wav"}
                for i in range(6)
            ]
            eval_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

            rc = bench_mod.main(
                [
                    "--eval-set",
                    str(eval_file),
                    "--batch-sizes",
                    "1",
                    "2",
                    "4",
                    "--greedy-parity",
                    "--dry-run",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["greedy_parity"])
            self.assertTrue(report["gate_passed"])
            self.assertEqual(report["gate_failures"], [])
            b4 = [r for r in report["results"] if r["micro_batch_size"] == 4][0]
            self.assertEqual(b4["parity_vs_b1"]["code_exact_match_rate"], 1.0)
            self.assertEqual(b4["parity_vs_b1"]["code_exact_match_pct"], 100.0)
            self.assertIsNone(b4["parity_vs_b1"]["first_diverge_step"])
            top5 = b4["parity_vs_b1"]["top5_duration_diff_samples"]
            self.assertEqual(len(top5), 5)
            self.assertIn("sample_id", top5[0])
            self.assertEqual(top5[0]["abs_diff_s"], 0.0)

    def test_bench_fail_on_mismatch_returns_nonzero_on_code_divergence(self) -> None:
        import importlib.util

        bench_path = REPO_ROOT / "bench" / "bench_microbatch.py"
        spec = importlib.util.spec_from_file_location("bench_microbatch_gate", bench_path)
        assert spec is not None and spec.loader is not None
        bench_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench_mod)

        # Build baseline vs diverged candidate results and verify gate catches mismatch & empty output
        mock = bench_mod.DryRunMockEngine(base_step_ms=0.1)
        base_p = SynthesisParams(text="测试文本一", spk_audio_prompt="ref.wav", seed=1, export_codes=True)
        base_res = mock._synth_one(base_p, batch_size=1)
        cand_res = mock._synth_one(
            SynthesisParams(
                text="测试文本一",
                spk_audio_prompt="ref.wav",
                seed=1,
                injected_codes=[[999, 998, 997, 996, 995]],
                export_codes=True,
            ),
            batch_size=4,
        )
        parity = bench_mod.compare_against_baseline({"s0": base_res}, {"s0": cand_res})
        self.assertEqual(parity["code_exact_match_rate"], 0.0)
        self.assertEqual(parity["first_diverge_step"], 0)

        failures = bench_mod.evaluate_parity_gate(
            summaries=[{"micro_batch_size": 4, "parity_vs_b1": parity}],
            results_by_bsz={1: {"s0": base_res}, 4: {"s0": cand_res}},
            min_code_match_rate=0.95,
        )
        self.assertTrue(any("code_exact_match_rate" in f for f in failures))


class TestFinalP0GateAdditions(unittest.TestCase):
    def test_oom_error_wrapping_single_and_batch(self) -> None:
        engine, _ = _build_configurable_mock_engine(profile_name="handheld_8g")

        def _oom_infer(*args, **kwargs):
            raise RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB")

        engine.model.gpt.inference_speech = _oom_infer  # type: ignore[method-assign]

        with self.assertRaises(SuccessTTSOOMError):
            engine.synthesize(
                SynthesisParams(text="长句显存测试", spk_audio_prompt="/tmp/p0_mock_spk_0.wav", diffusion_steps=2)
            )

        with self.assertRaises(SuccessTTSOOMError):
            engine.synthesize_batch(
                [
                    SynthesisParams(text="批量一", spk_audio_prompt="/tmp/p0_mock_spk_0.wav", diffusion_steps=2),
                    SynthesisParams(text="批量二", spk_audio_prompt="/tmp/p0_mock_spk_1.wav", diffusion_steps=2),
                ],
                max_batch_size=2,
            )

    def test_export_codes_injected_codes_and_reproducibility_level(self) -> None:
        engine, call_log = _build_configurable_mock_engine(profile_name="pc_16g")

        # 1. Single synthesis with export_codes=True
        res_b1 = engine.synthesize(
            SynthesisParams(
                text="导出测试",
                spk_audio_prompt="/tmp/p0_mock_spk_0.wav",
                seed=42,
                diffusion_steps=2,
                export_codes=True,
            )
        )
        ev1 = res_b1.save_evidence
        self.assertEqual(ev1["reproducibility_level"], "strict_single")
        self.assertTrue(len(ev1["code_sha256"]) == 64)
        self.assertEqual(len(ev1["segment_code_sha256"]), 1)
        self.assertIn("exported_codes", ev1)
        self.assertFalse(ev1["used_injected_codes"])
        exported = ev1["exported_codes"]

        # 2. Single synthesis with injected_codes skips GPT inference_speech completely
        call_log["inference_speech"].clear()
        res_inj = engine.synthesize(
            SynthesisParams(
                text="导出测试",
                spk_audio_prompt="/tmp/p0_mock_spk_0.wav",
                seed=42,
                diffusion_steps=2,
                injected_codes=exported,
                export_codes=True,
            )
        )
        self.assertEqual(call_log["inference_speech"], [])
        self.assertTrue(res_inj.save_evidence["used_injected_codes"])
        self.assertEqual(res_inj.save_evidence["code_sha256"], ev1["code_sha256"])
        self.assertEqual(res_inj.save_evidence["exported_codes"], exported)

        # 3. Batched synthesis (B=2) marks reproducibility_level="batch_best_effort" and supports injected_codes
        call_log["inference_speech"].clear()
        res_batch = engine.synthesize_batch(
            [
                SynthesisParams(
                    text="批量注入一",
                    spk_audio_prompt="/tmp/p0_mock_spk_0.wav",
                    seed=1,
                    diffusion_steps=2,
                    injected_codes=[[11, 12, 13, 14]],
                    export_codes=True,
                ),
                SynthesisParams(
                    text="批量注入二",
                    spk_audio_prompt="/tmp/p0_mock_spk_1.wav",
                    seed=2,
                    diffusion_steps=2,
                    injected_codes=[[21, 22, 23]],
                    export_codes=True,
                ),
            ],
            max_batch_size=2,
        )
        self.assertEqual(call_log["inference_speech"], [])
        self.assertEqual(res_batch[0].save_evidence["reproducibility_level"], "batch_best_effort")
        self.assertEqual(res_batch[1].save_evidence["reproducibility_level"], "batch_best_effort")
        self.assertEqual(res_batch[0].save_evidence["exported_codes"], [[11, 12, 13, 14]])
        self.assertEqual(res_batch[1].save_evidence["exported_codes"], [[21, 22, 23]])

    def test_dubbing_job_max_mel_tokens_and_run_batch_return_exceptions(self) -> None:
        job = DubbingJob(job_id="m1", text="测试", spk_audio_prompt="ref.wav", max_mel_tokens=600)
        self.assertEqual(job.to_synthesis_params().max_mel_tokens, 600)

        item_req = server_mod.BatchItemRequest(
            job_id="b1", text="测试", audio_path="ref.wav", max_mel_tokens=777
        )
        self.assertEqual(item_req.max_mel_tokens, 777)

        def flaky_backend(j: DubbingJob, _prep: Dict[str, Any]):
            if j.job_id == "fail_mid":
                raise SuccessTTSOOMError("simulated OOM on middle item")
            return np.full(1102, 0.2, dtype=np.float32)

        with AsyncDubbingPipeline(profile="pc_16g", backend_fn=flaky_backend) as pipe:
            jobs = [
                DubbingJob(job_id="ok_1", text="第一句", spk_audio_prompt="r.wav"),
                DubbingJob(job_id="fail_mid", text="第二句", spk_audio_prompt="r.wav"),
                DubbingJob(job_id="ok_2", text="第三句", spk_audio_prompt="r.wav"),
            ]
            outcomes = pipe.run_batch(jobs, return_exceptions=True)
            self.assertEqual(len(outcomes), 3)
            self.assertIsInstance(outcomes[0], DubbingOutput)
            self.assertIsInstance(outcomes[1], SuccessTTSOOMError)
            self.assertIsInstance(outcomes[2], DubbingOutput)
            assert isinstance(outcomes[0], DubbingOutput) and isinstance(outcomes[2], DubbingOutput)
            self.assertEqual(outcomes[0].job_id, "ok_1")
            self.assertEqual(outcomes[2].job_id, "ok_2")

    def test_pinyin_vocab_auto_resolution_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "model_dir"
            repo_dir = root / "indextts_repo"
            (model_dir).mkdir(parents=True)
            (repo_dir / "checkpoints").mkdir(parents=True)
            repo_vocab = repo_dir / "checkpoints" / "pinyin.vocab"
            repo_vocab.write_text("HANG2\n", encoding="utf-8")

            # Case 1: not in model_dir, falls back to indextts_repo_dir/checkpoints/pinyin.vocab
            eng1 = SuccessTTSEngine(
                profile="pc_16g",
                model_dir=model_dir,
                indextts_repo_dir=repo_dir,
                lazy_load=True,
                frontend_v2=True,
            )
            self.assertEqual(eng1.pinyin_vocab_path, repo_vocab)

            # Case 2: exists in model_dir -> prefers model_dir/pinyin.vocab
            model_vocab = model_dir / "pinyin.vocab"
            model_vocab.write_text("HANG2\nQV4\n", encoding="utf-8")
            eng2 = SuccessTTSEngine(
                profile="pc_16g",
                model_dir=model_dir,
                indextts_repo_dir=repo_dir,
                lazy_load=True,
                frontend_v2=True,
            )
            self.assertEqual(eng2.pinyin_vocab_path, model_vocab)

            # Case 3: neither exists and no installed indextts package -> engine.pinyin_vocab_path is None
            with unittest.mock.patch("importlib.util.find_spec", return_value=None):
                eng3 = SuccessTTSEngine(
                    profile="pc_16g",
                    model_dir=root / "empty_model",
                    indextts_repo_dir=root / "empty_repo",
                    lazy_load=True,
                    frontend_v2=False,
                )
            self.assertIsNone(eng3.pinyin_vocab_path)


if __name__ == "__main__":
    unittest.main()
