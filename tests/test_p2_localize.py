"""CPU-only unit tests for P2-1 Three-Arm Extreme-Emotion Artifact Localization."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from bench import p2_localize_artifacts as p2
from successtts import DEFAULT_SAMPLING_RATE


class TestP2LocalizeArtifacts(unittest.TestCase):
    def test_dsp_metrics_sine_vs_noise(self) -> None:
        sr = DEFAULT_SAMPLING_RATE
        n = int(sr * 0.5)
        t = np.arange(n, dtype=np.float32) / float(sr)
        sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        m_sine = p2.compute_dsp_metrics(
            sine, sr, save_evidence={"preclamp_peak_float": 0.5, "hit_max_mel_tokens": False}
        )
        self.assertAlmostEqual(m_sine["duration_s"], 0.5, places=2)
        self.assertLess(m_sine["hf_6_11k_ratio"], 0.05)
        self.assertEqual(m_sine["flatness_spikes"], 0)
        self.assertAlmostEqual(m_sine["preclamp_peak_float"], 0.5, places=4)
        self.assertFalse(m_sine["hit_max_mel_tokens"])

        rng = np.random.default_rng(1234)
        noise = (0.4 * rng.normal(0.0, 1.0, size=n)).astype(np.float32)
        m_noise = p2.compute_dsp_metrics(
            noise, sr, save_evidence={"preclamp_peak_float": 1.25, "hit_max_mel_tokens": True}
        )
        self.assertGreater(m_noise["hf_6_11k_ratio"], 0.25)
        self.assertGreater(m_noise["flatness_spikes"], 0)
        self.assertAlmostEqual(m_noise["preclamp_peak_float"], 1.25, places=4)
        self.assertTrue(m_noise["hit_max_mel_tokens"])

    def test_dry_run_cli_produces_valid_json_md_and_wavs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "p2_out"
            out_json = out_dir / "report.json"
            out_md = out_dir / "summary.md"

            rc = p2.main(
                [
                    "--dry-run",
                    "--sample-ids",
                    "B01_kara_scream",
                    "B03_shout_clip_01",
                    "--num-seeds",
                    "2",
                    "--out-dir",
                    str(out_dir),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["schema_version"], "p2_localize_v1")
            self.assertIn("overall_summary", report)
            self.assertIn("comparison", report["overall_summary"])
            self.assertIn("primary_variance_driver", report["overall_summary"]["comparison"])

            required_metrics = {
                "duration_s",
                "rms_dbfs",
                "peak_dbfs",
                "preclamp_peak_float",
                "hf_6_11k_ratio",
                "flatness_spikes",
                "hit_max_mel_tokens",
            }
            runs = report["runs"]
            self.assertGreater(len(runs), 0)
            arm1_runs = [r for r in runs if r["arm"] == "arm1"]
            arm2_runs = [r for r in runs if r["arm"] == "arm2"]
            self.assertGreater(len(arm1_runs), 0)
            self.assertGreater(len(arm2_runs), 0)

            for rec in runs:
                wav_path = Path(rec["wav_path"])
                self.assertTrue(wav_path.is_file(), f"Missing WAV: {wav_path}")
                with wave.open(str(wav_path), "rb") as wf:
                    self.assertEqual(wf.getframerate(), DEFAULT_SAMPLING_RATE)
                    self.assertGreater(wf.getnframes(), 0)
                self.assertTrue(required_metrics.issubset(set(rec["metrics"].keys())))

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Arm1 (S2Mel/CFM)", md_text)
            self.assertIn("Arm2 (GPT)", md_text)
            self.assertIn("B01_kara_scream", md_text)

    def test_arm1_passes_injected_codes_and_arm2_varies_gpt_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "p2_direct"
            engine = p2.DryRunMockEngine()
            samples = [
                {
                    "sample_id": "B01_kara_scream",
                    "text": "爱丽丝！爱丽丝！不！",
                    "spk_audio_prompt": "/dry_run/refs/B01_spk.wav",
                    "emo_audio_prompt": "/dry_run/refs/B01_emo.wav",
                    "emo_alpha": 1.0,
                }
            ]
            clean_ref = "/dry_run/refs/C01_short_01_clean.wav"

            report = p2.run_localization(
                engine=engine,
                samples=samples,
                out_dir=out_dir,
                clean_ref_wav=clean_ref,
                cfm_noise_seeds=[101, 102, 103, 104],
                arm2_seeds=[42, 43, 44, 45],
                dry_run=True,
            )

            # 1 baseline + (4 cfm seeds + 2 steps + 1 cfg0.5 + 1 clean_ref = 8 Arm 1) + (5 cells * 4 seeds = 20 Arm 2) = 29
            self.assertEqual(len(engine.call_history), 29)
            self.assertEqual(len(report["runs"]), 29)

            baseline_call = engine.call_history[0]
            self.assertIsNone(baseline_call["injected_codes"])
            self.assertTrue(baseline_call["export_codes"])

            arm1_calls = engine.call_history[1:9]
            arm2_calls = engine.call_history[9:]

            # Arm 1: every single call MUST pass non-empty identical injected_codes
            ref_injected = arm1_calls[0]["injected_codes"]
            self.assertIsNotNone(ref_injected)
            self.assertGreater(len(ref_injected), 0)
            self.assertGreater(len(ref_injected[0]), 0)
            for call in arm1_calls:
                self.assertEqual(call["injected_codes"], ref_injected)

            self.assertEqual(
                {c["seed"] for c in arm1_calls[:4]},
                {101, 102, 103, 104},
            )
            self.assertTrue({25, 40}.issubset({c["diffusion_steps"] for c in arm1_calls}))
            self.assertTrue({0.7, 0.5}.issubset({c["cfg_rate"] for c in arm1_calls}))
            self.assertIn(clean_ref, {c["spk_audio_prompt"] for c in arm1_calls})

            # Arm 2: every single call MUST have injected_codes=None and vary (temp, rep_pen, emo_alpha) & seeds
            for call in arm2_calls:
                self.assertIsNone(call["injected_codes"])
            observed_cells = {
                (call["temperature"], call["repetition_penalty"], call["emo_alpha"])
                for call in arm2_calls
            }
            self.assertEqual(observed_cells, set(p2.DEFAULT_ARM2_CELLS))
            self.assertEqual({call["seed"] for call in arm2_calls}, {42, 43, 44, 45})


if __name__ == "__main__":
    unittest.main()
