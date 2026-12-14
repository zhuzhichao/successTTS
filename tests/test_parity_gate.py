"""CPU-only unit tests for P0 3-Checkpoint Tensor Parity & ASR Readback Gate.

Covers:
  - Chinese text normalization, CER, char similarity, char overlap, and non-verbal exemption.
  - Crosstalk detection (including synthetic B=4 speaking row 0's text -> MUST fail gate
    with non-zero exit code via CLI --asr-only).
  - Checkpoint 1 (Greedy Discrete Codes) comparison & gating logic.
  - Checkpoint 2 (Injected B=1 Codes -> GPT Latent) comparison & gating logic on mock tensors.
  - Checkpoint 3 (Injected B=1 Codes + Fixed Noise -> CFM Mel & Waveform) comparison & gating logic.
  - End-to-end capture_engine_intermediates + run_batch_with_capture on CPU mock SuccessTTSEngine.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from bench import verify_parity_gate as vpg
from successtts import (
    DEFAULT_SAMPLING_RATE,
    SuccessTTSEngine,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
)


def _make_synth_result(
    duration_s: float,
    freq_hz: float = 220.0,
    exported_codes: List[List[int]] | None = None,
    seed: int = 42,
    amp: float = 0.4,
    phase: float = 0.0,
) -> SynthesisResult:
    n_samples = int(round(duration_s * DEFAULT_SAMPLING_RATE))
    t = np.arange(n_samples, dtype=np.float32) / float(DEFAULT_SAMPLING_RATE)
    wav = (amp * np.sin(2.0 * np.pi * freq_hz * t + phase)).astype(np.float32)
    pcm16, ev = apply_pre_pcm_peak_limit_v2([wav], sampling_rate=DEFAULT_SAMPLING_RATE)
    if exported_codes is not None:
        ev["exported_codes"] = [list(seg) for seg in exported_codes]
    wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=DEFAULT_SAMPLING_RATE)
    return SynthesisResult(
        wav_bytes=wav_bytes,
        sampling_rate=DEFAULT_SAMPLING_RATE,
        duration=pcm16.shape[0] / float(DEFAULT_SAMPLING_RATE),
        seed=seed,
        save_evidence=ev,
    )


class TestEvalRowNormalization(unittest.TestCase):
    def test_accepts_id_ref_wav_and_default_aliases(self) -> None:
        rows = [
            {
                "id": "line_001",
                "sample_id": "sample_000",
                "text": "准备迎敌！",
                "ref_wav": "/tmp/spk1.wav",
                "emo_audio_prompt": "/tmp/emo1.wav",
                "emo_alpha": 0.75,
            },
            {
                "sample_id": "A02_FIB",
                "text": "收到指令。",
                "spk_wav": "/tmp/spk2.wav",
                "emo_wav": "/tmp/emo2.wav",
                "default_emo_alpha": 0.9,
            },
        ]
        norm = vpg.normalize_eval_rows(rows)
        self.assertEqual(norm[0]["sample_id"], "line_001")
        self.assertEqual(norm[0]["spk_audio_prompt"], "/tmp/spk1.wav")
        self.assertEqual(norm[0]["emo_audio_prompt"], "/tmp/emo1.wav")
        self.assertAlmostEqual(norm[0]["emo_alpha"], 0.75)

        self.assertEqual(norm[1]["sample_id"], "A02_FIB")
        self.assertEqual(norm[1]["spk_audio_prompt"], "/tmp/spk2.wav")
        self.assertEqual(norm[1]["emo_audio_prompt"], "/tmp/emo2.wav")
        self.assertAlmostEqual(norm[1]["emo_alpha"], 0.9)


class TestASRMetricsAndCrosstalk(unittest.TestCase):
    def test_normalize_cer_and_similarity(self) -> None:
        self.assertEqual(vpg.normalize_zh_text("你好，世界！FIB-123 "), "你好世界fib123")
        self.assertAlmostEqual(vpg.compute_cer("准备迎敌！", "准备迎敌"), 0.0)
        self.assertAlmostEqual(vpg.compute_cer("准备迎敌", "准备迎战"), 0.25)
        self.assertAlmostEqual(vpg.compute_char_similarity("准备迎敌！", "准备迎敌"), 1.0)
        self.assertAlmostEqual(vpg.compute_char_similarity("准备迎敌", "准备迎战"), 0.75)
        self.assertAlmostEqual(vpg.compute_char_overlap("准备迎敌", "准备迎战"), 0.75)

    def test_asr_gate_passes_on_clean_transcripts(self) -> None:
        samples = [
            {"sample_id": "s0", "text": "准备迎敌，别让他们靠近城门！"},
            {"sample_id": "s1", "text": "放心，交给我来断后。"},
            {"sample_id": "s2", "text": "前方的迷雾里好像有东西在移动。"},
            {"sample_id": "s3", "text": "收到指令，立刻前往东南方高地支援。"},
        ]
        b1 = {
            "s0": "准备迎敌，别让他们靠近城门",
            "s1": "放心，交给我来断后",
            "s2": "前方的迷雾里好像有东西在移动",
            "s3": "收到指令，立刻前往东南方高地支援",
        }
        b4 = {
            "s0": "准备迎敌别让他们靠近城门",
            "s1": "放心交给我来断后",
            "s2": "前方的迷雾里好像有东西在移动",
            "s3": "收到指令立刻前往东南方高地支援",
        }
        res = vpg.evaluate_asr_readback_gate(samples, b1, b4)
        self.assertTrue(res["passed"], res["failures"])
        self.assertEqual(res["crosstalk_count"], 0)
        self.assertGreaterEqual(res["mean_bn_vs_b1_char_sim"], 0.99)

    def test_asr_gate_nonverbal_scream_exemption(self) -> None:
        samples = [
            {"sample_id": "s0", "text": "准备迎敌，别让他们靠近城门！"},
            {"sample_id": "s1", "text": "啊！"},
            {"sample_id": "s2", "text": "收到指令，立刻前往东南方高地支援。"},
        ]
        b1 = {
            "s0": "准备迎敌，别让他们靠近城门",
            "s1": "",  # non-verbal scream -> Whisper outputs empty
            "s2": "收到指令，立刻前往东南方高地支援",
        }
        b4 = {
            "s0": "准备迎敌，别让他们靠近城门",
            "s1": "呃",
            "s2": "收到指令，立刻前往东南方高地支援",
        }
        res = vpg.evaluate_asr_readback_gate(samples, b1, b4)
        self.assertTrue(res["passed"], res["failures"])
        s1_entry = [x for x in res["per_sample"] if x["sample_id"] == "s1"][0]
        self.assertTrue(s1_entry["nonverbal_exempt"])

    def test_synthetic_crosstalk_b4_speaks_row0_fails_gate_and_cli_exits_nonzero(self) -> None:
        samples = [
            {"sample_id": "s0", "text": "准备迎敌，别让他们靠近城门！"},
            {"sample_id": "s1", "text": "放心，交给我来断后，你先撤离。"},
            {"sample_id": "s2", "text": "前方的迷雾里好像有东西在移动。"},
            {"sample_id": "s3", "text": "收到指令，立刻前往东南方高地支援。"},
        ]
        b1 = {
            "s0": "准备迎敌，别让他们靠近城门",
            "s1": "放心，交给我来断后，你先撤离",
            "s2": "前方的迷雾里好像有东西在移动",
            "s3": "收到指令，立刻前往东南方高地支援",
        }
        # Synthetic bug: B=4 row 1, 2, 3 all speak row 0's text (classic vq2emb/batch crosstalk)!
        b4_crosstalk = {
            "s0": "准备迎敌，别让他们靠近城门",
            "s1": "准备迎敌，别让他们靠近城门",
            "s2": "准备迎敌，别让他们靠近城门",
            "s3": "准备迎敌，别让他们靠近城门",
        }
        res = vpg.evaluate_asr_readback_gate(samples, b1, b4_crosstalk)
        self.assertFalse(res["passed"])
        self.assertEqual(res["crosstalk_count"], 3)
        matched_ids = {ev["sample_id"]: ev["matched_other_id"] for ev in res["crosstalk_events"]}
        self.assertEqual(matched_ids, {"s1": "s0", "s2": "s0", "s3": "s0"})

        # Also verify CLI --asr-only returns non-zero exit code (1) on crosstalk
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_path = root / "eval.jsonl"
            with eval_path.open("w", encoding="utf-8") as fh:
                for row in samples:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            wavs_dir = root / "wavs"
            (wavs_dir / "b1").mkdir(parents=True)
            (wavs_dir / "b4").mkdir(parents=True)
            dummy_wav = _make_synth_result(0.2).wav_bytes
            for row in samples:
                sid = row["sample_id"]
                (wavs_dir / "b1" / f"{sid}.wav").write_bytes(dummy_wav)
                (wavs_dir / "b4" / f"{sid}.wav").write_bytes(dummy_wav)
            out_json = root / "report.json"

            def _fake_transcribe(wav_paths_by_id: Dict[str, Path], asr_model_path: str, device: str = "cuda:0"):
                first_path = next(iter(wav_paths_by_id.values()))
                if first_path.parent.name == "b1":
                    return dict(b1)
                return dict(b4_crosstalk)

            with mock.patch.object(vpg, "transcribe_wavs_with_whisper", side_effect=_fake_transcribe):
                rc = vpg.main(
                    [
                        "--eval-set",
                        str(eval_path),
                        "--limit",
                        "4",
                        "--batch-size",
                        "4",
                        "--asr-only",
                        "--wavs-dir",
                        str(wavs_dir),
                        "--asr-model",
                        "/fake/whisper",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 1)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(report["gate_passed"])
            self.assertEqual(report["checkpoints"]["checkpoint4"]["crosstalk_count"], 3)


class TestCheckpoint123Gating(unittest.TestCase):
    def test_checkpoint1_passes_with_small_single_sample_drift(self) -> None:
        b1: Dict[str, SynthesisResult] = {}
        bn: Dict[str, SynthesisResult] = {}
        for i in range(8):
            sid = f"s{i}"
            codes = [[10, 20, 30, 40]]
            b1[sid] = _make_synth_result(1.0, exported_codes=codes)
            if i == 7:
                # 1/8 drift -> exact_match_rate = 0.875 >= 0.85, dur_diff = 0.05 <= 0.15
                bn[sid] = _make_synth_result(1.05, exported_codes=[[10, 20, 31, 40]])
            else:
                bn[sid] = _make_synth_result(1.0, exported_codes=codes)

        cp1 = vpg.evaluate_checkpoint1_codes(b1, bn)
        self.assertTrue(cp1["passed"], cp1["failures"])
        self.assertAlmostEqual(cp1["exact_match_rate"], 0.875)
        self.assertEqual(cp1["earliest_diverge_step"], 2)

    def test_checkpoint1_fails_on_low_exact_match_or_large_dur_diff(self) -> None:
        b1 = {
            "s0": _make_synth_result(1.0, exported_codes=[[1, 2, 3]]),
            "s1": _make_synth_result(1.0, exported_codes=[[4, 5, 6]]),
        }
        bn_bad_codes = {
            "s0": _make_synth_result(1.0, exported_codes=[[1, 9, 3]]),
            "s1": _make_synth_result(1.0, exported_codes=[[4, 5, 6]]),
        }
        cp1_codes = vpg.evaluate_checkpoint1_codes(b1, bn_bad_codes)
        self.assertFalse(cp1_codes["passed"])
        self.assertAlmostEqual(cp1_codes["exact_match_rate"], 0.5)

        bn_bad_dur = {
            "s0": _make_synth_result(1.30, exported_codes=[[1, 2, 3]]),
            "s1": _make_synth_result(1.0, exported_codes=[[4, 5, 6]]),
        }
        cp1_dur = vpg.evaluate_checkpoint1_codes(b1, bn_bad_dur)
        self.assertFalse(cp1_dur["passed"])
        self.assertGreater(cp1_dur["max_dur_diff_s"], 0.15)

    def test_checkpoint2_latent_gating(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.standard_normal((12, 32)).astype(np.float32)

        # Pass: tiny numerical noise
        cand_ok = base + rng.normal(0.0, 1e-5, size=base.shape).astype(np.float32)
        cp2_ok = vpg.evaluate_checkpoint2_latent({"s0": [base]}, {"s0": [cand_ok]})
        self.assertTrue(cp2_ok["passed"], cp2_ok["failures"])
        self.assertGreaterEqual(cp2_ok["min_cosine_sim"], 0.9999)
        self.assertLess(cp2_ok["max_abs_diff"], 1e-2)

        # Fail: large max_abs_diff
        cand_drift = base.copy()
        cand_drift[0, 0] += 0.05
        cp2_drift = vpg.evaluate_checkpoint2_latent({"s0": [base]}, {"s0": [cand_drift]})
        self.assertFalse(cp2_drift["passed"])

        # Fail: shape mismatch
        cand_shape = np.zeros((10, 32), dtype=np.float32)
        cp2_shape = vpg.evaluate_checkpoint2_latent({"s0": [base]}, {"s0": [cand_shape]})
        self.assertFalse(cp2_shape["passed"])

    def test_checkpoint3_cfm_and_wav_gating(self) -> None:
        rng = np.random.default_rng(456)
        mel = rng.standard_normal((80, 24)).astype(np.float32)
        b1_res = {"s0": _make_synth_result(0.5, freq_hz=300.0)}
        bn_res_ok = {"s0": _make_synth_result(0.5, freq_hz=300.0)}

        cp3_ok = vpg.evaluate_checkpoint3_cfm_and_wav(
            {"s0": [mel]}, {"s0": [mel + 1e-5]}, b1_res, bn_res_ok
        )
        self.assertTrue(cp3_ok["passed"], cp3_ok["failures"])
        self.assertEqual(cp3_ok["max_dur_diff_s"], 0.0)
        self.assertLess(cp3_ok["max_wav_rmse"], 1e-2)

        # Fail: waveform differs (RMSE >= 1e-2)
        bn_res_bad_wav = {"s0": _make_synth_result(0.5, freq_hz=450.0)}
        cp3_bad_wav = vpg.evaluate_checkpoint3_cfm_and_wav(
            {"s0": [mel]}, {"s0": [mel]}, b1_res, bn_res_bad_wav
        )
        self.assertFalse(cp3_bad_wav["passed"])

        # Fail: duration differs (dur_diff > 0.0)
        bn_res_bad_dur = {"s0": _make_synth_result(0.55, freq_hz=300.0)}
        cp3_bad_dur = vpg.evaluate_checkpoint3_cfm_and_wav(
            {"s0": [mel]}, {"s0": [mel]}, b1_res, bn_res_bad_dur
        )
        self.assertFalse(cp3_bad_dur["passed"])


class TestEndToEndCaptureOnMockEngine(unittest.TestCase):
    def _build_mock_engine(self) -> SuccessTTSEngine:
        class MockTokenizer:
            def tokenize(self, text: str) -> List[str]:
                return list(text.strip())

            def split_segments(self, tokens: List[str], max_len: int) -> List[List[str]]:
                return [tokens[i : i + max_len] for i in range(0, len(tokens), max_len)]

            def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
                return [10 + (ord(ch) % 50) for ch in tokens]

        class MockGPT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stop_text_token = 1
                self.stop_mel_token = 8193

            def merge_emovec(self, spk, emo, spk_lens, emo_lens, alpha=1.0):
                return torch.ones((spk.shape[0], 16), dtype=torch.float32)

            def get_conditioning(self, spk_t, cond_lens):
                return torch.ones((spk_t.shape[0], 4, 16), dtype=torch.float32)

            def inference_speech(self, spk, text_tokens, emo, **kwargs):
                bsz = int(text_tokens.shape[0])
                max_t = int(text_tokens.shape[1])
                codes = torch.full((bsz, max_t + 1), self.stop_mel_token, dtype=torch.long)
                for b in range(bsz):
                    valid = text_tokens[b][text_tokens[b] != self.stop_text_token]
                    n = max(2, int(valid.numel()))
                    seq = (valid[:n].long() * 3 + 100) % 4000
                    codes[b, :n] = seq
                cond_lat = torch.ones((bsz, 4, 16), dtype=torch.float32)
                return codes, cond_lat

            def forward(self, cond_lat, text_tokens, text_lens, codes, code_lens, *args, **kwargs):
                bsz, t_c = codes.shape
                out = torch.zeros((bsz, t_c, 16), dtype=torch.float32)
                for b in range(bsz):
                    cl = int(code_lens[b].item())
                    vals = codes[b, :cl].float().unsqueeze(-1) * 0.001
                    out[b, :cl, :] = vals.expand(cl, 16)
                return out

        class MockGPTLayer(nn.Module):
            def forward(self, x):
                return x * 1.0

        class MockLengthRegulator(nn.Module):
            def forward(self, x, ylens=None, n_quantizers=3, f0=None):
                bsz = x.shape[0]
                t_out = int(ylens[0].item()) if ylens is not None else x.shape[1]
                out = torch.zeros((bsz, max(1, t_out), 16), dtype=torch.float32)
                out[:, : min(t_out, x.shape[1]), :] = x[:, : min(t_out, x.shape[1]), :]
                return (out,)

        class MockCFMEstimator(nn.Module):
            def forward(self, x, prompt, x_lens, t, style, mu):
                return x * 0.1 + mu.transpose(1, 2)[:, : x.shape[1], :] * 0.05

        class MockCFM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_channels = 8
                self.zero_prompt_speech_token = False
                self.estimator = MockCFMEstimator()

        class MockS2Mel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.models = nn.ModuleDict(
                    {
                        "gpt_layer": MockGPTLayer(),
                        "length_regulator": MockLengthRegulator(),
                        "cfm": MockCFM(),
                    }
                )

        class MockQuantizer:
            def vq2emb(self, codes_3d):
                # codes_3d: [1, B, T] -> return [B, 16, T]
                c = codes_3d[0].float().unsqueeze(1) * 0.0005
                return c.expand(-1, 16, -1)

        class MockSemanticCodec:
            def __init__(self) -> None:
                self.quantizer = MockQuantizer()

            def quantize(self, emb):
                return None, torch.zeros((emb.shape[0], 4, 16), dtype=torch.float32)

        class MockBigVGAN(nn.Module):
            def forward(self, mel):
                # mel: [1, C, T_mel] -> deterministic audio of length T_mel * 256
                t_mel = int(mel.shape[-1])
                base = mel.mean(dim=1).repeat_interleave(256, dim=-1)
                return torch.tanh(base[:, : t_mel * 256]) * 0.4

        class MockModel:
            def __init__(self) -> None:
                self.device = "cpu"
                self.dtype = None
                self.stop_mel_token = 8193
                self.tokenizer = MockTokenizer()
                self.gpt = MockGPT()
                self.s2mel = MockS2Mel()
                self.semantic_codec = MockSemanticCodec()
                self.bigvgan = MockBigVGAN()

        from successtts.engine import _file_cache_key

        engine = SuccessTTSEngine(profile="pc_16g", lazy_load=True)
        engine.model = MockModel()
        # Pre-populate speaker cache so no disk audio loading occurs
        spk_cond = torch.ones((1, 8, 16), dtype=torch.float32)
        style = torch.ones((1, 16), dtype=torch.float32)
        prompt_cond = torch.zeros((1, 6, 16), dtype=torch.float32)
        ref_mel = torch.zeros((1, 8, 6), dtype=torch.float32)
        engine.spk_cache.put(_file_cache_key("mock_ref.wav"), (spk_cond, style, prompt_cond, ref_mel))
        return engine

    def test_cp1_cp2_cp3_pass_end_to_end_with_hooks(self) -> None:
        engine = self._build_mock_engine()
        samples = vpg.normalize_eval_rows(
            [
                {"id": "u0", "text": "准备迎敌！", "ref_wav": "mock_ref.wav"},
                {"id": "u1", "text": "收到指令，立刻前往支援。", "ref_wav": "mock_ref.wav"},
                {"id": "u2", "text": "放心交给我来断后。", "ref_wav": "mock_ref.wav"},
                {"id": "u3", "text": "任务完成准备撤离。", "ref_wav": "mock_ref.wav"},
            ]
        )
        greedy_pairs = vpg.build_greedy_params_list(samples, seed=42, export_codes=True)
        b1_cp1, _, _ = vpg.run_batch_with_capture(engine, greedy_pairs, batch_size=1)
        b4_cp1, _, _ = vpg.run_batch_with_capture(engine, greedy_pairs, batch_size=4)
        cp1 = vpg.evaluate_checkpoint1_codes(b1_cp1, b4_cp1)
        self.assertTrue(cp1["passed"], cp1["failures"])
        self.assertEqual(cp1["exact_match_rate"], 1.0)

        b1_codes = {
            sid: res.save_evidence["exported_codes"] for sid, res in b1_cp1.items()
        }
        inj_pairs = vpg.build_greedy_params_list(
            samples, seed=42, export_codes=True, injected_codes_by_id=b1_codes
        )
        b1_inj, b1_lat, b1_mel = vpg.run_batch_with_capture(
            engine, inj_pairs, batch_size=1, capture_codes_by_id=b1_codes
        )
        b4_inj, b4_lat, b4_mel = vpg.run_batch_with_capture(
            engine, inj_pairs, batch_size=4, capture_codes_by_id=b1_codes
        )
        self.assertEqual(set(b1_lat.keys()), {"u0", "u1", "u2", "u3"})
        self.assertEqual(set(b4_lat.keys()), {"u0", "u1", "u2", "u3"})
        self.assertEqual(set(b1_mel.keys()), {"u0", "u1", "u2", "u3"})
        self.assertEqual(set(b4_mel.keys()), {"u0", "u1", "u2", "u3"})

        cp2 = vpg.evaluate_checkpoint2_latent(b1_lat, b4_lat)
        cp3 = vpg.evaluate_checkpoint3_cfm_and_wav(b1_mel, b4_mel, b1_inj, b4_inj)
        self.assertTrue(cp2["passed"], cp2["failures"])
        self.assertTrue(cp3["passed"], cp3["failures"])
        self.assertGreaterEqual(cp2["min_cosine_sim"], 0.99999)
        self.assertLess(cp3["max_wav_rmse"], 1e-4)
        self.assertEqual(cp3["max_dur_diff_s"], 0.0)

        # Ensure forward pre-hooks were cleanly removed after capture
        self.assertEqual(len(engine.model.s2mel.models["gpt_layer"]._forward_pre_hooks), 0)
        self.assertEqual(len(engine.model.bigvgan._forward_pre_hooks), 0)


if __name__ == "__main__":
    unittest.main()
