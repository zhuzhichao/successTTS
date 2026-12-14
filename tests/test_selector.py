"""CPU-only unit tests for P2-2 Best-of-N Selector and Extreme-Emotion Ablation."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from bench import p2_ablation_best_of_n as ablation
from successtts import (
    DEFAULT_SAMPLING_RATE,
    BestOfNRunner,
    CandidateMetrics,
    DubbingJob,
    SelectorConfig,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    compute_candidate_metrics,
    compute_codes_sha256,
    encode_pcm16_wav_bytes,
    select_best_candidate,
    synthesize_best_of_n,
)
from successtts.engine import _combine_code_sha256, _compute_code_sha256


def _make_clean_speech_like(
    dur_s: float = 1.0,
    sr: int = DEFAULT_SAMPLING_RATE,
    f0: float = 220.0,
    amp: float = 0.55,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    wav = (
        0.65 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    return (amp * wav).astype(np.float32)


def _make_hf_screech(
    dur_s: float = 1.0,
    sr: int = DEFAULT_SAMPLING_RATE,
    amp: float = 0.55,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    wav = (
        0.20 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.80 * np.sin(2.0 * np.pi * 8200.0 * t)
    )
    return (amp * wav).astype(np.float32)


def _make_flatness_burst(
    dur_s: float = 1.0,
    sr: int = DEFAULT_SAMPLING_RATE,
    seed: int = 7,
) -> np.ndarray:
    n = int(round(dur_s * sr))
    rng = np.random.default_rng(seed)
    return (0.45 * rng.normal(0.0, 1.0, size=n)).astype(np.float32)


def _make_clipped_wave(
    dur_s: float = 1.0,
    sr: int = DEFAULT_SAMPLING_RATE,
) -> np.ndarray:
    clean = _make_clean_speech_like(dur_s=dur_s, sr=sr, amp=2.2)
    return np.clip(clean, -1.0, 1.0).astype(np.float32)


def _make_synth_result(
    wav: np.ndarray,
    codes: List[List[int]],
    *,
    sr: int = DEFAULT_SAMPLING_RATE,
    seed: int = 42,
    batch_seed: int = 42,
    batch_index: int = 0,
    batch_size: int = 4,
    preclamp_peak_override: Optional[float] = None,
    hit_max_mel_tokens: bool = False,
    empty_wav: bool = False,
) -> SynthesisResult:
    if empty_wav:
        wav_bytes = b""
        ev = {
            "preclamp_peak_float": 0.0,
            "hit_max_mel_tokens": hit_max_mel_tokens,
            "exported_codes": codes,
            "code_sha256": compute_codes_sha256(codes),
            "code_len": sum(len(s) for s in codes),
            "batch_seed": batch_seed,
            "batch_index": batch_index,
            "batch_size": batch_size,
        }
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sampling_rate=sr,
            duration=0.0,
            seed=seed,
            save_evidence=ev,
            timings={"gpu_total_s": 0.01},
        )

    pcm16, ev = apply_pre_pcm_peak_limit_v2([wav], sampling_rate=sr, interval_silence_ms=0)
    if preclamp_peak_override is not None:
        ev["preclamp_peak_float"] = float(preclamp_peak_override)
    ev["hit_max_mel_tokens"] = bool(hit_max_mel_tokens)
    ev["exported_codes"] = [list(seg) for seg in codes]
    ev["code_sha256"] = compute_codes_sha256(codes)
    ev["code_len"] = sum(len(s) for s in codes)
    ev["batch_seed"] = batch_seed
    ev["batch_index"] = batch_index
    ev["batch_size"] = batch_size
    wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=sr)
    return SynthesisResult(
        wav_bytes=wav_bytes,
        sampling_rate=sr,
        duration=pcm16.shape[0] / float(sr),
        seed=seed,
        save_evidence=ev,
        timings={"gpu_total_s": 0.01},
    )


class _MockBatchEngine:
    """Mock engine returning pre-configured SynthesisResults from synthesize_batch."""

    def __init__(self, results: List[SynthesisResult]) -> None:
        self._results = results
        self.batch_calls: List[List[SynthesisParams]] = []

    def synthesize_batch(
        self,
        prepared_batch: Sequence[SynthesisParams],
        max_batch_size: Optional[int] = None,
    ) -> List[SynthesisResult]:
        self.batch_calls.append(list(prepared_batch))
        return list(self._results)


class TestHardGatesAndAsrVeto(unittest.TestCase):
    def test_hard_reject_hit_max_mel_tokens(self) -> None:
        wav = _make_clean_speech_like(1.0)
        m = compute_candidate_metrics(wav, DEFAULT_SAMPLING_RATE, hit_max_mel_tokens=True)
        self.assertTrue(m.hard_failed)
        self.assertIn("hit_max_mel_tokens", m.fail_reasons)

    def test_hard_reject_empty_and_none_audio(self) -> None:
        m_empty = compute_candidate_metrics(np.zeros(0, dtype=np.float32), DEFAULT_SAMPLING_RATE)
        self.assertTrue(m_empty.is_empty)
        self.assertTrue(m_empty.hard_failed)
        self.assertIn("empty_audio", m_empty.fail_reasons)

        m_none = compute_candidate_metrics(None, DEFAULT_SAMPLING_RATE)
        self.assertTrue(m_none.is_empty)
        self.assertTrue(m_none.hard_failed)

    def test_hard_reject_nan_and_inf(self) -> None:
        wav_nan = _make_clean_speech_like(0.5)
        wav_nan[100] = np.nan
        m_nan = compute_candidate_metrics(wav_nan, DEFAULT_SAMPLING_RATE)
        self.assertTrue(m_nan.has_nan_or_inf)
        self.assertTrue(m_nan.hard_failed)
        self.assertIn("nan_or_inf", m_nan.fail_reasons)

        wav_inf = _make_clean_speech_like(0.5)
        wav_inf[200] = np.inf
        m_inf = compute_candidate_metrics(wav_inf, DEFAULT_SAMPLING_RATE)
        self.assertTrue(m_inf.has_nan_or_inf)
        self.assertTrue(m_inf.hard_failed)

    def test_hard_reject_extreme_dur_ratio(self) -> None:
        # Too short: 0.2s vs ref 1.0s => ratio 0.20 < 0.35
        m_short = compute_candidate_metrics(_make_clean_speech_like(0.2), DEFAULT_SAMPLING_RATE, ref_dur_s=1.0)
        self.assertTrue(m_short.hard_failed)
        self.assertTrue(any(r.startswith("dur_ratio_too_low") for r in m_short.fail_reasons))

        # Too long: 4.0s vs ref 1.0s => ratio 4.0 > 3.5
        m_long = compute_candidate_metrics(_make_clean_speech_like(4.0), DEFAULT_SAMPLING_RATE, ref_dur_s=1.0)
        self.assertTrue(m_long.hard_failed)
        self.assertTrue(any(r.startswith("dur_ratio_too_high") for r in m_long.fail_reasons))

        # Acceptable: 1.2s vs ref 1.0s => ratio 1.2
        m_ok = compute_candidate_metrics(_make_clean_speech_like(1.2), DEFAULT_SAMPLING_RATE, ref_dur_s=1.0)
        self.assertFalse(m_ok.hard_failed)

    def test_loose_asr_cer_veto_only_never_ranks(self) -> None:
        wav_clean = _make_clean_speech_like(1.0)
        wav_hf = _make_hf_screech(1.0)

        # Obvious collapse: cer=0.95 with len(text) >= 6 => hard vetoed
        m_vetoed = compute_candidate_metrics(
            wav_clean, DEFAULT_SAMPLING_RATE, asr_cer=0.95, text_len=10, candidate_index=0
        )
        self.assertTrue(m_vetoed.hard_failed)
        self.assertTrue(any(r.startswith("asr_cer_veto") for r in m_vetoed.fail_reasons))

        # Short scream: cer=0.95 with len(text) == 3 < 6 => NOT vetoed
        m_short_scream = compute_candidate_metrics(
            wav_clean, DEFAULT_SAMPLING_RATE, asr_cer=0.95, text_len=3, candidate_index=1
        )
        self.assertFalse(m_short_scream.hard_failed)

        # Ranking check: clean DSP with cer=0.75 MUST beat noisy HF screech with cer=0.05!
        m_clean_high_cer = compute_candidate_metrics(
            wav_clean, DEFAULT_SAMPLING_RATE, asr_cer=0.75, text_len=12, candidate_index=0
        )
        m_screech_low_cer = compute_candidate_metrics(
            wav_hf, DEFAULT_SAMPLING_RATE, asr_cer=0.05, text_len=12, candidate_index=1
        )
        self.assertFalse(m_clean_high_cer.hard_failed)
        self.assertFalse(m_screech_low_cer.hard_failed)
        res = select_best_candidate([m_clean_high_cer, m_screech_low_cer])
        self.assertFalse(res.all_failed)
        self.assertEqual(res.selected_index, 0)
        self.assertLess(m_clean_high_cer.dsp_penalty, m_screech_low_cer.dsp_penalty)


class TestDSPRankingAndAllFailed(unittest.TestCase):
    def test_dsp_ranking_prefers_clean_over_artifacts(self) -> None:
        sr = DEFAULT_SAMPLING_RATE
        c_clipped = compute_candidate_metrics(
            _make_clipped_wave(1.0, sr), sr, ref_dur_s=1.0, preclamp_peak=1.6, candidate_index=0
        )
        c_burst = compute_candidate_metrics(
            _make_flatness_burst(1.0, sr), sr, ref_dur_s=1.0, preclamp_peak=0.8, candidate_index=1
        )
        c_screech = compute_candidate_metrics(
            _make_hf_screech(1.0, sr), sr, ref_dur_s=1.0, preclamp_peak=0.6, candidate_index=2
        )
        c_clean = compute_candidate_metrics(
            _make_clean_speech_like(1.0, sr), sr, ref_dur_s=1.0, preclamp_peak=0.55, candidate_index=3
        )

        self.assertGreater(c_burst.flatness_spikes, 0)
        self.assertEqual(c_clean.flatness_spikes, 0)
        self.assertGreater(c_screech.hf_6_11k_ratio, 0.5)
        self.assertLess(c_clean.hf_6_11k_ratio, 0.05)
        self.assertGreater(c_clipped.clipping_ratio, 0.1)

        res = select_best_candidate([c_clipped, c_burst, c_screech, c_clean])
        self.assertFalse(res.all_failed)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.selected_index, 3)
        self.assertIsNotNone(res.winning_metrics)
        assert res.winning_metrics is not None
        self.assertEqual(res.winning_metrics.candidate_index, 3)

    def test_duration_closeness_tiebreaker(self) -> None:
        sr = DEFAULT_SAMPLING_RATE
        c_far = compute_candidate_metrics(
            _make_clean_speech_like(2.0, sr), sr, ref_dur_s=1.0, preclamp_peak=0.55, candidate_index=0
        )
        c_close = compute_candidate_metrics(
            _make_clean_speech_like(1.02, sr), sr, ref_dur_s=1.0, preclamp_peak=0.55, candidate_index=1
        )
        res = select_best_candidate([c_far, c_close])
        self.assertEqual(res.selected_index, 1)

    def test_all_failed_explicit_status_and_audit_fallback(self) -> None:
        sr = DEFAULT_SAMPLING_RATE
        c0 = compute_candidate_metrics(np.zeros(0, dtype=np.float32), sr, candidate_index=0)
        c1 = compute_candidate_metrics(
            _make_clean_speech_like(1.0, sr), sr, hit_max_mel_tokens=True, preclamp_peak=0.55, candidate_index=1
        )
        wav_nan = _make_clean_speech_like(1.0, sr)
        wav_nan[0] = np.nan
        c2 = compute_candidate_metrics(wav_nan, sr, candidate_index=2)
        c3 = compute_candidate_metrics(
            _make_flatness_burst(1.0, sr), sr, hit_max_mel_tokens=True, preclamp_peak=1.2, candidate_index=3
        )

        res = select_best_candidate([c0, c1, c2, c3])
        self.assertTrue(res.all_failed)
        self.assertEqual(res.status, "all_failed")
        self.assertIsNone(res.selected_index)
        self.assertIsNone(res.winning_metrics)
        # Audit fallback should pick c1 (finite, non-empty, 1 fail reason, lowest DSP penalty)
        self.assertEqual(res.best_fallback_index, 1)


class TestCodesSha256AndBestOfNRunner(unittest.TestCase):
    def test_codes_sha256_determinism_and_engine_parity(self) -> None:
        seg1 = [12, 345, 678, 90]
        seg2 = [42, 43, 44]
        h_single = compute_codes_sha256([seg1])
        self.assertEqual(h_single, _compute_code_sha256(seg1))
        self.assertEqual(h_single, compute_codes_sha256([list(seg1)]))

        h_multi = compute_codes_sha256([seg1, seg2])
        expected_multi = _combine_code_sha256(
            [_compute_code_sha256(seg1), _compute_code_sha256(seg2)]
        )
        self.assertEqual(h_multi, expected_multi)
        self.assertEqual(compute_codes_sha256([]), "")

    def test_best_of_n_runner_single_microbatch_and_code_export(self) -> None:
        sr = DEFAULT_SAMPLING_RATE
        codes_list = [
            [[100, 101, 102, 103]],
            [[200, 201, 202, 203]],
            [[300, 301, 302, 303]],
            [[400, 401, 402, 403]],
        ]
        mock_results = [
            _make_synth_result(
                _make_flatness_burst(1.0, sr), codes_list[0], seed=42, batch_seed=42, batch_index=0
            ),
            _make_synth_result(
                _make_clean_speech_like(1.0, sr),
                codes_list[1],
                seed=43,
                batch_seed=42,
                batch_index=1,
                hit_max_mel_tokens=True,  # Hard rejected despite clean audio!
            ),
            _make_synth_result(
                _make_clean_speech_like(1.0, sr),
                codes_list[2],
                seed=44,
                batch_seed=42,
                batch_index=2,
                preclamp_peak_override=0.55,
            ),
            _make_synth_result(
                _make_hf_screech(1.0, sr), codes_list[3], seed=45, batch_seed=42, batch_index=3
            ),
        ]
        engine = _MockBatchEngine(mock_results)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = Path(tmpdir) / "winner.wav"
            job = DubbingJob(
                job_id="B01_test",
                text="爱丽丝！爱丽丝！不！",
                spk_audio_prompt="spk.wav",
                emo_audio_prompt="emo.wav",
                emo_alpha=1.0,
                repetition_penalty=10.0,
                seed=42,
                output_path=str(out_wav),
            )
            res = synthesize_best_of_n(
                engine,
                job,
                num_candidates=4,
                temperature=0.6,
                ref_dur_s=1.0,
            )

            # Single B=4 micro-batch call
            self.assertEqual(len(engine.batch_calls), 1)
            self.assertEqual(len(engine.batch_calls[0]), 4)
            for idx, p in enumerate(engine.batch_calls[0]):
                self.assertTrue(p.export_codes)
                self.assertTrue(p.do_sample)
                self.assertFalse(p.strict_deterministic)
                self.assertEqual(p.temperature, 0.6)
                self.assertEqual(p.emo_alpha, 1.0)  # Policy: never auto-override emo_alpha
                self.assertEqual(p.seed, 42 + idx)
                self.assertIsNone(p.output_path)

            # Candidate 2 must win (0 has burst, 1 hit_max_mel_tokens, 3 has HF screech)
            self.assertFalse(res.all_failed)
            self.assertEqual(res.status, "ok")
            self.assertEqual(res.selected_index, 2)
            self.assertEqual(res.candidate_index, 2)
            self.assertEqual(res.batch_seed, 42)
            self.assertEqual(res.seed, 44)
            self.assertEqual(res.temperature, 0.6)
            self.assertEqual(res.repetition_penalty, 10.0)
            self.assertEqual(res.exported_codes, codes_list[2])
            self.assertEqual(res.codes_sha256, compute_codes_sha256(codes_list[2]))
            self.assertIsNotNone(res.wav_bytes)
            self.assertEqual(len(res.candidate_audit), 4)
            self.assertTrue(out_wav.is_file())
            self.assertEqual(out_wav.read_bytes(), res.wav_bytes)

    def test_best_of_n_runner_all_failed_does_not_write_output(self) -> None:
        sr = DEFAULT_SAMPLING_RATE
        mock_results = [
            _make_synth_result(
                _make_clean_speech_like(1.0, sr),
                [[10, 11]],
                seed=42 + i,
                batch_seed=42,
                batch_index=i,
                hit_max_mel_tokens=True,
            )
            for i in range(4)
        ]
        engine = _MockBatchEngine(mock_results)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = Path(tmpdir) / "should_not_exist.wav"
            job = DubbingJob(
                job_id="B_fail",
                text="测试全失败回退处理",
                spk_audio_prompt="spk.wav",
                emo_alpha=0.8,
                seed=42,
                output_path=str(out_wav),
            )
            runner = BestOfNRunner(engine=engine, num_candidates=4, temperature=0.6)
            res = runner.run(job, ref_dur_s=1.0)

            self.assertTrue(res.all_failed)
            self.assertEqual(res.status, "all_failed")
            self.assertIsNone(res.selected_index)
            self.assertIsNone(res.wav_bytes)
            self.assertIsNone(res.exported_codes)
            self.assertEqual(res.codes_sha256, "")
            self.assertIsNotNone(res.best_fallback_index)
            self.assertFalse(out_wav.exists())


class TestP2AblationBestOfNCLI(unittest.TestCase):
    def test_dry_run_cli_and_whisper_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "ablation_out"
            rc = ablation.main(
                [
                    "--dry-run",
                    "--groups",
                    "B_extreme",
                    "C_control",
                    "--arms",
                    "baseline_t08,single_t06,best4_t06",
                    "--output-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(rc, 0)

            report_path = out_dir / "ablation_report.json"
            summary_path = out_dir / "summary.md"
            self.assertTrue(report_path.is_file())
            self.assertTrue(summary_path.is_file())

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["arm_order"], ["baseline_t08", "single_t06", "best4_t06"])
            self.assertEqual(report["num_samples"], 5)

            for arm_name in ["baseline_t08", "single_t06", "best4_t06"]:
                arm_dir = out_dir / arm_name
                self.assertTrue(arm_dir.is_dir())
                recs = report["arms"][arm_name]["records"]
                self.assertEqual(len(recs), 5)
                for r in recs:
                    self.assertTrue(r["exported_codes_sha256"])
                    self.assertIn("all_failed", r)
                    self.assertIn("flatness_spikes", r)
                    self.assertIn("hf_6_11k_ratio", r)
                    self.assertIn("preclamp_peak", r)
                    self.assertIn("hit_max_mel_tokens", r)
                    self.assertIn("wall_time_s", r)
                    self.assertIn("lines_per_hour", r)
                    wav_p = Path(r["wav_path"])
                    self.assertTrue(wav_p.is_file())
                    with wave.open(str(wav_p), "rb") as wf:
                        self.assertEqual(wf.getframerate(), DEFAULT_SAMPLING_RATE)
                        self.assertGreater(wf.getnframes(), 0)

            md = summary_path.read_text(encoding="utf-8")
            self.assertIn("## Group: B_extreme", md)
            self.assertIn("## Group: C_control", md)
            self.assertIn("## Overall", md)
            self.assertIn("`baseline_t08`", md)
            self.assertIn("`single_t06`", md)
            self.assertIn("`best4_t06`", md)

            # Verify separate-pass Whisper readback helper updates CER cleanly
            def _mock_transcribe(wav_map: Any, model_dir: str, device: str) -> Any:
                return {k: "今天天气不错" for k in wav_map}

            ablation.run_whisper_pass(
                report,
                whisper_model_dir="mock_whisper",
                device="cpu",
                transcribe_fn=_mock_transcribe,
            )
            stats = ablation.compute_summary_stats(report)
            self.assertIsNotNone(stats["overall"]["best4_t06"]["median_whisper_cer"])


if __name__ == "__main__":
    unittest.main()
