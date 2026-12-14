#!/usr/bin/env python3
"""P2-1 Three-Arm Extreme-Emotion Artifact Localization Script for successTTS.

Localizes whether metallic / burst / clipping / collapse artifacts on extreme-emotion
samples (scream, shout, cry, distort) originate in:
  - Arm 1 (Fixed GPT Speech Codes -> Vary Downstream S2Mel/CFM & Ref):
      Captures baseline discrete GPT speech codes (export_codes=True) and replays
      those EXACT injected_codes across:
        * CFM noise seeds (default: [101, 102, 103, 104])
        * diffusion_steps (25 vs 40)
        * cfg_rate (0.7 vs 0.5)
        * optional --clean-ref-wav (or calm C01_short_01 ref fallback)
  - Arm 2 (Vary GPT Sampling with fixed downstream S2Mel/CFM settings):
      Varies (temperature, repetition_penalty, emo_alpha) across:
        (0.8, 10.0, 0.8), (0.8, 3.0, 0.8), (0.6, 3.0, 0.8),
        (0.6, 10.0, 0.8), (0.8, 3.0, 1.0)
      with --num-seeds 4 per cell (default seeds: [42, 43, 44, 45]).

For every generated WAV:
  - Saves WAV to <out-dir>/wavs/{arm}/{sample_id}_{variant}.wav
  - Computes inline pure-CPU DSP metrics (duration_s, rms_dbfs, peak_dbfs,
    preclamp_peak_float, hf_6_11k_ratio, flatness_spikes, hit_max_mel_tokens)
  - Writes structured JSON report (--out-json) + concise Markdown variance summary
    comparing Arm 1 vs Arm 2.

Supports --dry-run (pure-CPU mock engine) for offline CLI & metric verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.bench_microbatch import (
    DEFAULT_EVAL_SET,
    DEFAULT_INDEXTTS_REPO,
    DEFAULT_MODEL_DIR,
    decode_wav_float32,
    load_eval_samples,
)
from bench.verify_parity_gate import normalize_eval_rows
from successtts import (
    DEFAULT_SAMPLING_RATE,
    SuccessTTSEngine,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
)

# ---------------------------------------------------------------------------
# Experiment defaults
# ---------------------------------------------------------------------------

DEFAULT_SAMPLE_IDS: Tuple[str, ...] = (
    "B01_kara_scream",
    "B03_shout_clip_01",
    "B14_cry_sob_02",
    "B19_distort_02",
)
DEFAULT_CLEAN_REF_SAMPLE_ID = "C01_short_01"
DEFAULT_CFM_NOISE_SEEDS: Tuple[int, ...] = (101, 102, 103, 104)
DEFAULT_ARM1_DIFFUSION_STEPS: Tuple[int, ...] = (25, 40)
DEFAULT_ARM1_CFG_RATES: Tuple[float, ...] = (0.7, 0.5)
DEFAULT_ARM2_CELLS: Tuple[Tuple[float, float, float], ...] = (
    (0.8, 10.0, 0.8),
    (0.8, 3.0, 0.8),
    (0.6, 3.0, 0.8),
    (0.6, 10.0, 0.8),
    (0.8, 3.0, 1.0),
)
DEFAULT_BASE_SEED = 42
DEFAULT_NUM_SEEDS = 4
DEFAULT_BASELINE_STEPS = 25
DEFAULT_BASELINE_CFG_RATE = 0.7
DEFAULT_BASELINE_TEMP = 0.8
DEFAULT_BASELINE_REP_PEN = 10.0
DEFAULT_BASELINE_EMO_ALPHA = 0.8

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Inline pure-CPU DSP metrics (NumPy only, aligned with indextts_lab/eval/dsp_metrics.py)
# ---------------------------------------------------------------------------


def compute_dsp_metrics(
    wav: np.ndarray,
    sr: int,
    save_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute pure-CPU DSP artifact metrics on a mono float32 waveform."""
    wav_1d = np.asarray(wav, dtype=np.float64).reshape(-1)
    n = int(wav_1d.shape[0])
    dur = float(n) / float(sr) if sr > 0 else 0.0

    ev = save_evidence or {}
    preclamp_raw = ev.get("preclamp_peak_float")
    preclamp_peak = float(preclamp_raw) if preclamp_raw is not None else None
    hit_max = bool(ev.get("hit_max_mel_tokens", False))

    if n == 0 or sr <= 0:
        return {
            "duration_s": 0.0,
            "rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "preclamp_peak_float": preclamp_peak,
            "hf_6_11k_ratio": 0.0,
            "flatness_spikes": 0,
            "hit_max_mel_tokens": hit_max,
        }

    abs_wav = np.abs(wav_1d)
    peak = float(np.max(abs_wav))
    rms = float(np.sqrt(np.mean(wav_1d * wav_1d)))
    peak_dbfs = 20.0 * math.log10(max(peak, _EPS))
    rms_dbfs = 20.0 * math.log10(max(rms, _EPS))

    # Framed STFT: ~25ms Hann window, 10ms hop (pure NumPy)
    nperseg = min(max(256, int(round(sr * 0.025))), n)
    nfft = 1 << (nperseg - 1).bit_length()
    hop = max(1, int(round(sr * 0.010)))
    n_frames = 1 + max(0, (n - nperseg) // hop)

    if n_frames > 0 and n >= nperseg:
        idx = np.arange(nperseg)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = wav_1d[idx]  # (T, nperseg)
        window = np.hanning(nperseg)
        win_norm = float(np.sum(window)) or 1.0
        spec = np.fft.rfft(frames * window[None, :], n=nfft, axis=1) / win_norm
        power = (np.abs(spec) ** 2)  # (T, F)
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))

        total_mask = freqs >= 20.0
        nyq = float(sr) / 2.0
        hf_hi = min(11000.0, nyq)
        hf_mask = (freqs >= 6000.0) & (freqs <= hf_hi)

        total_energy = float(np.sum(power[:, total_mask])) if np.any(total_mask) else 0.0
        hf_energy = float(np.sum(power[:, hf_mask])) if np.any(hf_mask) else 0.0
        hf_ratio = hf_energy / max(total_energy, _EPS)

        # Frame-level RMS for active-frame gating (> -40 dBFS)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        frame_rms_db = 20.0 * np.log10(np.maximum(frame_rms, _EPS))
        active_mask = frame_rms_db > -40.0

        # Spectral flatness per frame on freqs >= 20 Hz
        if np.any(total_mask):
            p_pos = np.maximum(power[:, total_mask], 1e-20)
            geo_mean = np.exp(np.mean(np.log(p_pos), axis=1))
            arith_mean = np.mean(p_pos, axis=1)
            sfm = geo_mean / np.maximum(arith_mean, 1e-20)
            flatness_spikes = int(np.sum((sfm > 0.35) & active_mask))
        else:
            flatness_spikes = 0
    else:
        hf_ratio = 0.0
        flatness_spikes = 0

    return {
        "duration_s": round(dur, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "preclamp_peak_float": round(preclamp_peak, 6) if preclamp_peak is not None else None,
        "hf_6_11k_ratio": round(hf_ratio, 6),
        "flatness_spikes": int(flatness_spikes),
        "hit_max_mel_tokens": hit_max,
    }


def compute_dsp_metrics_from_wav_bytes(
    wav_bytes: bytes,
    save_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    wav, sr = decode_wav_float32(wav_bytes)
    return compute_dsp_metrics(wav, sr, save_evidence=save_evidence)


# ---------------------------------------------------------------------------
# Pure-CPU dry-run mock engine
# ---------------------------------------------------------------------------


class DryRunMockEngine:
    """Deterministic CPU-only mock matching SuccessTTSEngine.synthesize() contract.

    Records all SynthesisParams calls in ``self.call_history`` so unit tests can
    verify Arm 1 (injected_codes passed) vs Arm 2 (injected_codes=None and
    temperature/repetition_penalty/emo_alpha varied).
    """

    def __init__(self, sampling_rate: int = DEFAULT_SAMPLING_RATE) -> None:
        self.sampling_rate = int(sampling_rate)
        self.call_history: List[Dict[str, Any]] = []

    @staticmethod
    def _stable_hash_int(payload: str) -> int:
        return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)

    def synthesize(self, params: SynthesisParams) -> SynthesisResult:
        t0 = time.perf_counter()
        self.call_history.append(
            {
                "text": params.text,
                "spk_audio_prompt": params.spk_audio_prompt,
                "emo_audio_prompt": params.emo_audio_prompt,
                "emo_alpha": params.emo_alpha,
                "cfg_rate": params.cfg_rate,
                "repetition_penalty": params.repetition_penalty,
                "diffusion_steps": params.diffusion_steps,
                "seed": params.seed,
                "temperature": params.temperature,
                "do_sample": params.do_sample,
                "injected_codes": (
                    [list(seg) for seg in params.injected_codes]
                    if params.injected_codes is not None
                    else None
                ),
                "export_codes": bool(params.export_codes),
            }
        )

        temp = float(params.temperature if params.temperature is not None else DEFAULT_BASELINE_TEMP)
        rep_pen = float(
            params.repetition_penalty if params.repetition_penalty is not None else DEFAULT_BASELINE_REP_PEN
        )
        emo_alpha = float(params.emo_alpha if params.emo_alpha is not None else DEFAULT_BASELINE_EMO_ALPHA)
        cfg_rate = float(params.cfg_rate if params.cfg_rate is not None else DEFAULT_BASELINE_CFG_RATE)
        diff_steps = int(params.diffusion_steps if params.diffusion_steps is not None else DEFAULT_BASELINE_STEPS)
        seed = int(params.seed if params.seed is not None else 0)

        if params.injected_codes is not None:
            codes_segs = [[int(c) for c in seg] for seg in params.injected_codes]
            if not codes_segs or any(len(seg) == 0 for seg in codes_segs):
                raise RuntimeError("Empty injected_codes provided to DryRunMockEngine.")
            used_injected = True
            hit_max = False
        else:
            # Synthesize deterministic discrete speech codes sensitive to GPT sampling params
            gpt_key = f"{params.text}|{params.emo_audio_prompt}|{temp:.3f}|{rep_pen:.3f}|{emo_alpha:.3f}|{seed}"
            rng_gpt = np.random.default_rng(self._stable_hash_int(gpt_key))
            base_len = max(18, min(90, len(params.text) * 4 + int(round((rep_pen - 3.0) * 1.2))))
            code_len = max(12, int(base_len + rng_gpt.integers(-4, 5)))
            seg_codes = rng_gpt.integers(10, 4096, size=code_len, dtype=np.int64).tolist()
            codes_segs = [seg_codes]
            used_injected = False
            hit_max = False

        flat_codes = [c for seg in codes_segs for c in seg]
        code_sha = hashlib.sha256(json.dumps(flat_codes).encode("utf-8")).hexdigest()

        # Duration proportional to code length (~0.02s/code token in mock)
        dur_s = max(0.35, min(2.5, len(flat_codes) * 0.02))
        n_samples = int(round(dur_s * self.sampling_rate))
        t = np.arange(n_samples, dtype=np.float64) / float(self.sampling_rate)

        # Deterministic waveform combining code-driven harmonics + CFM/ref-driven HF noise
        code_rng = np.random.default_rng(self._stable_hash_int(code_sha))
        cfm_key = f"{code_sha}|{params.spk_audio_prompt}|{seed}|{diff_steps}|{cfg_rate:.3f}"
        cfm_rng = np.random.default_rng(self._stable_hash_int(cfm_key))

        f0 = 180.0 + float(code_rng.uniform(0.0, 140.0))
        # High-energy scream/distort feel modulated by emo_alpha, rep_pen, cfg_rate
        is_clean_ref = "clean" in str(params.spk_audio_prompt).lower() or "c01" in str(
            params.spk_audio_prompt
        ).lower()
        ref_factor = 0.65 if is_clean_ref else 1.0
        amp = (0.55 + 0.35 * emo_alpha + 0.02 * (rep_pen - 3.0)) * ref_factor
        # Add subtle CFM/steps sensitivity
        amp *= 1.0 + 0.04 * (cfg_rate - 0.5) - 0.002 * (diff_steps - 25)

        wav = (
            0.65 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
            + 0.10 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
        )
        # Controlled high-frequency noise component (sensitive to codes + CFM noise + ref)
        hf_level = (0.04 + 0.06 * emo_alpha + 0.015 * temp) * ref_factor
        noise = cfm_rng.normal(0.0, 1.0, size=n_samples)
        # High-pass emphasize noise slightly via first difference
        hp_noise = np.diff(noise, prepend=noise[0]) * 0.5
        wav = (amp * wav + hf_level * hp_noise).astype(np.float32)

        pcm16, save_evidence = apply_pre_pcm_peak_limit_v2(
            [wav],
            sampling_rate=self.sampling_rate,
            interval_silence_ms=params.interval_silence_ms,
        )
        save_evidence["used_injected_codes"] = used_injected
        save_evidence["hit_max_mel_tokens"] = hit_max
        save_evidence["code_len"] = int(len(flat_codes))
        save_evidence["segment_code_lens"] = [len(seg) for seg in codes_segs]
        save_evidence["code_sha256"] = code_sha
        if params.export_codes:
            save_evidence["exported_codes"] = [list(seg) for seg in codes_segs]

        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=self.sampling_rate)
        if params.output_path:
            out_path = Path(params.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)

        elapsed = time.perf_counter() - t0
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sampling_rate=self.sampling_rate,
            duration=pcm16.shape[0] / float(self.sampling_rate),
            seed=seed,
            save_evidence=save_evidence,
            timings={"gpu_total_s": elapsed},
        )


# ---------------------------------------------------------------------------
# Sample loading & clean-ref resolution
# ---------------------------------------------------------------------------


def resolve_eval_set_path(eval_set_arg: Optional[str]) -> Optional[Path]:
    candidates: List[Path] = []
    if eval_set_arg:
        candidates.append(Path(eval_set_arg))
    candidates.append(Path(DEFAULT_EVAL_SET))
    candidates.append(REPO_ROOT / DEFAULT_EVAL_SET)
    candidates.append(REPO_ROOT.parent / "indextts_lab" / "eval" / "eval_set_48.jsonl")
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def select_samples_and_clean_ref(
    eval_set_path: Optional[Path],
    sample_ids: Sequence[str],
    clean_ref_wav: Optional[str] = None,
    clean_ref_sample_id: str = DEFAULT_CLEAN_REF_SAMPLE_ID,
    dry_run: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Load requested samples from eval_set_48.jsonl and resolve optional clean ref WAV."""
    all_rows: List[Dict[str, Any]] = []
    if eval_set_path is not None and eval_set_path.is_file():
        all_rows = normalize_eval_rows(load_eval_samples(eval_set_path))

    by_id: Dict[str, Dict[str, Any]] = {str(r["sample_id"]): r for r in all_rows}

    selected: List[Dict[str, Any]] = []
    missing: List[str] = []
    for sid in sample_ids:
        if sid in by_id:
            selected.append(by_id[sid])
        elif dry_run:
            selected.append(
                {
                    "sample_id": sid,
                    "group": "B_extreme",
                    "text": f"测试极端情绪台词，{sid}！不要过来！",
                    "spk_audio_prompt": f"/dry_run/refs/{sid}_spk.wav",
                    "emo_audio_prompt": f"/dry_run/refs/{sid}_emo.wav",
                    "emo_alpha": 1.0,
                }
            )
        else:
            missing.append(sid)

    if missing:
        raise FileNotFoundError(
            f"Requested sample_ids not found in eval set ({eval_set_path}): {missing}"
        )

    resolved_clean_ref = clean_ref_wav
    if not resolved_clean_ref:
        if clean_ref_sample_id in by_id:
            resolved_clean_ref = str(by_id[clean_ref_sample_id]["spk_audio_prompt"]) or None
        elif dry_run:
            resolved_clean_ref = f"/dry_run/refs/{clean_ref_sample_id}_clean.wav"

    return selected, resolved_clean_ref


# ---------------------------------------------------------------------------
# Three-arm localization experiment runner
# ---------------------------------------------------------------------------


def _extract_exported_codes(save_evidence: Dict[str, Any]) -> List[List[int]]:
    codes = save_evidence.get("exported_codes")
    if codes is None:
        codes = save_evidence.get("codes")
    if not codes or not isinstance(codes, list):
        raise RuntimeError(
            "Baseline synthesis did not return exported discrete codes in save_evidence "
            "(expected 'exported_codes' or 'codes')."
        )
    return [[int(c) for c in seg] for seg in codes]


def _summarize_metric_series(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "range": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "range": round(float(np.max(arr) - np.min(arr)), 6),
    }


def _summarize_runs(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metrics_keys = (
        "preclamp_peak_float",
        "hf_6_11k_ratio",
        "flatness_spikes",
        "duration_s",
        "rms_dbfs",
        "peak_dbfs",
    )
    summary: Dict[str, Any] = {"count": len(runs)}
    for k in metrics_keys:
        summary[k] = _summarize_metric_series([r["metrics"].get(k) for r in runs])
    hit_count = sum(1 for r in runs if bool(r["metrics"].get("hit_max_mel_tokens", False)))
    summary["hit_max_mel_tokens_count"] = int(hit_count)
    summary["hit_max_mel_tokens_rate"] = round(hit_count / float(len(runs)), 4) if runs else 0.0
    return summary


def _compute_localization_verdict(arm1_sum: Dict[str, Any], arm2_sum: Dict[str, Any]) -> Dict[str, Any]:
    """Compare Arm 2 vs Arm 1 standard deviations to flag primary artifact source."""
    ratios: Dict[str, Optional[float]] = {}
    arm2_wins = 0
    arm1_wins = 0
    for key in ("preclamp_peak_float", "hf_6_11k_ratio", "flatness_spikes", "duration_s"):
        s1 = (arm1_sum.get(key) or {}).get("std")
        s2 = (arm2_sum.get(key) or {}).get("std")
        if s1 is None or s2 is None:
            ratios[key] = None
            continue
        if s1 == 0.0 and s2 == 0.0:
            ratios[key] = 1.0
            continue
        ratio = float(s2) / max(float(s1), 1e-9)
        ratios[key] = round(ratio, 3)
        if ratio >= 1.5:
            arm2_wins += 1
        elif ratio <= (1.0 / 1.5):
            arm1_wins += 1

    if arm2_wins > arm1_wins and arm2_wins >= 2:
        driver = "GPT_CODES_DOMINATED"
    elif arm1_wins > arm2_wins and arm1_wins >= 2:
        driver = "S2MEL_CFM_DOMINATED"
    else:
        driver = "MIXED_OR_INCONCLUSIVE"
    return {
        "arm2_over_arm1_std_ratio": ratios,
        "primary_variance_driver": driver,
    }


def run_localization(
    engine: Any,
    samples: Sequence[Dict[str, Any]],
    out_dir: Path,
    clean_ref_wav: Optional[str] = None,
    cfm_noise_seeds: Sequence[int] = DEFAULT_CFM_NOISE_SEEDS,
    arm1_steps: Sequence[int] = DEFAULT_ARM1_DIFFUSION_STEPS,
    arm1_cfg_rates: Sequence[float] = DEFAULT_ARM1_CFG_RATES,
    arm2_cells: Sequence[Tuple[float, float, float]] = DEFAULT_ARM2_CELLS,
    arm2_seeds: Optional[Sequence[int]] = None,
    baseline_seed: int = DEFAULT_BASE_SEED,
    baseline_temp: float = DEFAULT_BASELINE_TEMP,
    baseline_rep_pen: float = DEFAULT_BASELINE_REP_PEN,
    baseline_emo_alpha: float = DEFAULT_BASELINE_EMO_ALPHA,
    baseline_steps: int = DEFAULT_BASELINE_STEPS,
    baseline_cfg_rate: float = DEFAULT_BASELINE_CFG_RATE,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run Baseline + Arm 1 (fixed GPT codes) + Arm 2 (varied GPT sampling)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if arm2_seeds is None:
        arm2_seeds = [baseline_seed + i for i in range(DEFAULT_NUM_SEEDS)]
    arm2_seeds_list = [int(s) for s in arm2_seeds]
    cfm_seeds_list = [int(s) for s in cfm_noise_seeds]
    anchor_cfm_seed = cfm_seeds_list[0] if cfm_seeds_list else int(baseline_seed)

    all_records: List[Dict[str, Any]] = []
    per_sample_reports: Dict[str, Any] = {}

    def _run_one(
        sample_id: str,
        arm: str,
        sub_arm: str,
        variant: str,
        params: SynthesisParams,
    ) -> Tuple[Dict[str, Any], SynthesisResult]:
        wav_path = out_dir / "wavs" / arm / f"{sample_id}_{variant}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        params.output_path = str(wav_path)

        t0 = time.perf_counter()
        res: SynthesisResult = engine.synthesize(params)
        elapsed_s = time.perf_counter() - t0
        if not wav_path.is_file():
            wav_path.write_bytes(res.wav_bytes)

        metrics = compute_dsp_metrics_from_wav_bytes(res.wav_bytes, save_evidence=res.save_evidence)
        ev = res.save_evidence or {}
        record = {
            "sample_id": sample_id,
            "arm": arm,
            "sub_arm": sub_arm,
            "variant": variant,
            "wav_path": str(wav_path),
            "params": {
                "spk_audio_prompt": params.spk_audio_prompt,
                "emo_audio_prompt": params.emo_audio_prompt,
                "seed": params.seed,
                "temperature": params.temperature,
                "repetition_penalty": params.repetition_penalty,
                "emo_alpha": params.emo_alpha,
                "diffusion_steps": params.diffusion_steps,
                "cfg_rate": params.cfg_rate,
                "used_injected_codes": bool(params.injected_codes is not None),
                "export_codes": bool(params.export_codes),
            },
            "evidence": {
                "code_len": ev.get("code_len"),
                "code_sha256": ev.get("code_sha256"),
                "used_injected_codes": bool(ev.get("used_injected_codes", params.injected_codes is not None)),
                "policy_id": ev.get("policy_id"),
            },
            "metrics": metrics,
            "elapsed_s": round(elapsed_s, 4),
        }
        all_records.append(record)
        return record, res

    for row in samples:
        sid = str(row["sample_id"])
        text = str(row["text"])
        spk_wav = str(row["spk_audio_prompt"])
        # Always pass explicit emo_audio_prompt so SuccessTTSEngine respects emo_alpha
        emo_wav = str(row.get("emo_audio_prompt") or spk_wav)

        # ------------------------------------------------------------------
        # Step 0: Baseline synthesis (export_codes=True)
        # ------------------------------------------------------------------
        base_params = SynthesisParams(
            text=text,
            spk_audio_prompt=spk_wav,
            emo_audio_prompt=emo_wav,
            emo_alpha=baseline_emo_alpha,
            cfg_rate=baseline_cfg_rate,
            repetition_penalty=baseline_rep_pen,
            diffusion_steps=baseline_steps,
            seed=baseline_seed,
            temperature=baseline_temp,
            do_sample=True,
            export_codes=True,
            injected_codes=None,
        )
        base_rec, base_res = _run_one(sid, "baseline", "baseline", "baseline", base_params)
        baseline_codes = _extract_exported_codes(base_res.save_evidence or {})

        # ------------------------------------------------------------------
        # Arm 1: Fixed GPT Speech Codes -> Vary Downstream S2Mel/CFM & Ref
        # ------------------------------------------------------------------
        arm1_records: List[Dict[str, Any]] = []

        # 1a: CFM noise seeds
        for cseed in cfm_seeds_list:
            p = SynthesisParams(
                text=text,
                spk_audio_prompt=spk_wav,
                emo_audio_prompt=emo_wav,
                emo_alpha=baseline_emo_alpha,
                cfg_rate=baseline_cfg_rate,
                repetition_penalty=baseline_rep_pen,
                diffusion_steps=baseline_steps,
                seed=cseed,
                temperature=baseline_temp,
                do_sample=True,
                export_codes=False,
                injected_codes=baseline_codes,
            )
            rec, _ = _run_one(sid, "arm1", "cfm_noise_seed", f"cfm_seed{cseed}", p)
            arm1_records.append(rec)

        # 1b: diffusion_steps (25 vs 40)
        seen_step_cfg = set()
        for steps in arm1_steps:
            key = (int(steps), float(baseline_cfg_rate))
            seen_step_cfg.add(key)
            p = SynthesisParams(
                text=text,
                spk_audio_prompt=spk_wav,
                emo_audio_prompt=emo_wav,
                emo_alpha=baseline_emo_alpha,
                cfg_rate=baseline_cfg_rate,
                repetition_penalty=baseline_rep_pen,
                diffusion_steps=int(steps),
                seed=anchor_cfm_seed,
                temperature=baseline_temp,
                do_sample=True,
                export_codes=False,
                injected_codes=baseline_codes,
            )
            rec, _ = _run_one(
                sid,
                "arm1",
                "diffusion_steps",
                f"steps{int(steps)}_cfg{baseline_cfg_rate}",
                p,
            )
            arm1_records.append(rec)

        # 1c: cfg_rate (0.7 vs 0.5)
        for cfg in arm1_cfg_rates:
            key = (int(baseline_steps), float(cfg))
            if key in seen_step_cfg:
                continue
            seen_step_cfg.add(key)
            p = SynthesisParams(
                text=text,
                spk_audio_prompt=spk_wav,
                emo_audio_prompt=emo_wav,
                emo_alpha=baseline_emo_alpha,
                cfg_rate=float(cfg),
                repetition_penalty=baseline_rep_pen,
                diffusion_steps=int(baseline_steps),
                seed=anchor_cfm_seed,
                temperature=baseline_temp,
                do_sample=True,
                export_codes=False,
                injected_codes=baseline_codes,
            )
            rec, _ = _run_one(
                sid,
                "arm1",
                "cfg_rate",
                f"steps{int(baseline_steps)}_cfg{cfg}",
                p,
            )
            arm1_records.append(rec)

        # 1d: Optional clean ref WAV paired with SAME injected_codes
        clean_ref_record: Optional[Dict[str, Any]] = None
        if clean_ref_wav:
            p = SynthesisParams(
                text=text,
                spk_audio_prompt=clean_ref_wav,
                emo_audio_prompt=clean_ref_wav,
                emo_alpha=baseline_emo_alpha,
                cfg_rate=baseline_cfg_rate,
                repetition_penalty=baseline_rep_pen,
                diffusion_steps=int(baseline_steps),
                seed=anchor_cfm_seed,
                temperature=baseline_temp,
                do_sample=True,
                export_codes=False,
                injected_codes=baseline_codes,
            )
            clean_ref_record, _ = _run_one(sid, "arm1", "clean_ref", "clean_ref", p)
            arm1_records.append(clean_ref_record)

        # ------------------------------------------------------------------
        # Arm 2: Fixed Downstream S2Mel/CFM Settings -> Vary GPT Sampling
        # ------------------------------------------------------------------
        arm2_records: List[Dict[str, Any]] = []
        arm2_by_cell: Dict[str, List[Dict[str, Any]]] = {}
        for temp, rep_pen, emo_alpha in arm2_cells:
            cell_key = f"t{temp}_rp{rep_pen}_ea{emo_alpha}"
            arm2_by_cell[cell_key] = []
            for seed in arm2_seeds_list:
                p = SynthesisParams(
                    text=text,
                    spk_audio_prompt=spk_wav,
                    emo_audio_prompt=emo_wav,
                    emo_alpha=float(emo_alpha),
                    cfg_rate=baseline_cfg_rate,
                    repetition_penalty=float(rep_pen),
                    diffusion_steps=int(baseline_steps),
                    seed=int(seed),
                    temperature=float(temp),
                    do_sample=True,
                    export_codes=True,
                    injected_codes=None,
                )
                rec, _ = _run_one(sid, "arm2", cell_key, f"{cell_key}_s{seed}", p)
                arm2_records.append(rec)
                arm2_by_cell[cell_key].append(rec)

        arm1_summary = _summarize_runs(arm1_records)
        arm2_summary = _summarize_runs(arm2_records)
        per_sample_reports[sid] = {
            "sample_id": sid,
            "text": text,
            "spk_audio_prompt": spk_wav,
            "emo_audio_prompt": emo_wav,
            "baseline": base_rec,
            "baseline_code_len": sum(len(seg) for seg in baseline_codes),
            "arm1_summary": arm1_summary,
            "arm1_sub_arms": {
                sub: _summarize_runs([r for r in arm1_records if r["sub_arm"] == sub])
                for sub in ("cfm_noise_seed", "diffusion_steps", "cfg_rate", "clean_ref")
                if any(r["sub_arm"] == sub for r in arm1_records)
            },
            "arm2_summary": arm2_summary,
            "arm2_cells": {k: _summarize_runs(v) for k, v in arm2_by_cell.items()},
            "comparison": _compute_localization_verdict(arm1_summary, arm2_summary),
        }

    overall_arm1 = _summarize_runs([r for r in all_records if r["arm"] == "arm1"])
    overall_arm2 = _summarize_runs([r for r in all_records if r["arm"] == "arm2"])
    overall_baseline = _summarize_runs([r for r in all_records if r["arm"] == "baseline"])

    return {
        "schema_version": "p2_localize_v1",
        "dry_run": bool(dry_run),
        "config": {
            "sample_ids": [str(r["sample_id"]) for r in samples],
            "clean_ref_wav": clean_ref_wav,
            "baseline_seed": baseline_seed,
            "cfm_noise_seeds": cfm_seeds_list,
            "arm1_diffusion_steps": [int(s) for s in arm1_steps],
            "arm1_cfg_rates": [float(c) for c in arm1_cfg_rates],
            "arm2_cells": [
                {"temperature": float(t), "repetition_penalty": float(rp), "emo_alpha": float(ea)}
                for t, rp, ea in arm2_cells
            ],
            "arm2_seeds": arm2_seeds_list,
            "out_dir": str(out_dir),
        },
        "overall_summary": {
            "baseline": overall_baseline,
            "arm1": overall_arm1,
            "arm2": overall_arm2,
            "comparison": _compute_localization_verdict(overall_arm1, overall_arm2),
        },
        "per_sample": per_sample_reports,
        "runs": all_records,
    }


# ---------------------------------------------------------------------------
# Markdown summary renderer
# ---------------------------------------------------------------------------


def _fmt_mean_std(stat: Optional[Dict[str, Any]], digits: int = 4) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    mean = float(stat["mean"])
    std = float(stat.get("std") or 0.0)
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def render_markdown_summary(report: Dict[str, Any]) -> str:
    """Render a concise Markdown table comparing Arm 1 vs Arm 2 variance."""
    lines: List[str] = []
    mode_tag = "DRY-RUN" if report.get("dry_run") else "GPU"
    lines.append(f"# P2-1 Artifact Localization Summary ({mode_tag})")
    lines.append("")

    overall = report.get("overall_summary") or {}
    comp = overall.get("comparison") or {}
    lines.append(
        f"- **Primary Variance Driver (Overall)**: `{comp.get('primary_variance_driver', 'UNKNOWN')}`"
    )
    ratios = comp.get("arm2_over_arm1_std_ratio") or {}
    ratio_str = ", ".join(f"{k}={v}" for k, v in ratios.items())
    lines.append(f"- **Arm2 / Arm1 Std Ratio**: {ratio_str}")
    lines.append(f"- **Clean Ref WAV**: `{report.get('config', {}).get('clean_ref_wav')}`")
    lines.append("")

    lines.append("## Per-Sample Arm 1 (Fixed Codes -> S2Mel/CFM) vs Arm 2 (Vary GPT Sampling)")
    lines.append("")
    lines.append(
        "| Sample | Arm | N | preclamp_peak (mean ± std) | hf_6_11k_ratio (mean ± std) "
        "| flatness_spikes (mean ± std) | duration_s (mean ± std) | hit_max | Driver |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")

    for sid, sdata in (report.get("per_sample") or {}).items():
        driver = (sdata.get("comparison") or {}).get("primary_variance_driver", "")
        for arm_label, arm_key in (("Arm1 (S2Mel/CFM)", "arm1_summary"), ("Arm2 (GPT)", "arm2_summary")):
            st = sdata.get(arm_key) or {}
            lines.append(
                f"| `{sid}` | {arm_label} | {st.get('count', 0)} "
                f"| {_fmt_mean_std(st.get('preclamp_peak_float'), 4)} "
                f"| {_fmt_mean_std(st.get('hf_6_11k_ratio'), 5)} "
                f"| {_fmt_mean_std(st.get('flatness_spikes'), 2)} "
                f"| {_fmt_mean_std(st.get('duration_s'), 3)} "
                f"| {st.get('hit_max_mel_tokens_count', 0)} "
                f"| `{driver if arm_key == 'arm2_summary' else ''}` |"
            )

    lines.append("")
    lines.append("## Overall Variance Comparison")
    lines.append("")
    lines.append(
        "| Arm | N | preclamp_peak (mean ± std) | hf_6_11k_ratio (mean ± std) "
        "| flatness_spikes (mean ± std) | duration_s (mean ± std) | hit_max_rate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, key in (("Baseline", "baseline"), ("Arm 1 (S2Mel/CFM)", "arm1"), ("Arm 2 (GPT)", "arm2")):
        st = overall.get(key) or {}
        lines.append(
            f"| {label} | {st.get('count', 0)} "
            f"| {_fmt_mean_std(st.get('preclamp_peak_float'), 4)} "
            f"| {_fmt_mean_std(st.get('hf_6_11k_ratio'), 5)} "
            f"| {_fmt_mean_std(st.get('flatness_spikes'), 2)} "
            f"| {_fmt_mean_std(st.get('duration_s'), 3)} "
            f"| {st.get('hit_max_mel_tokens_rate', 0.0):.2%} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="P2-1 Three-Arm Extreme-Emotion Artifact Localization for successTTS."
    )
    p.add_argument(
        "--eval-set",
        default=None,
        help="Path to eval_set_48.jsonl (auto-discovers indextts_lab/eval/eval_set_48.jsonl).",
    )
    p.add_argument(
        "--sample-ids",
        nargs="+",
        default=list(DEFAULT_SAMPLE_IDS),
        help="Target sample IDs from eval_set_48.jsonl.",
    )
    p.add_argument(
        "--clean-ref-wav",
        default=None,
        help="Optional clean reference WAV for Arm 1 clean-ref test (falls back to C01_short_01).",
    )
    p.add_argument(
        "--no-clean-ref",
        action="store_true",
        help="Disable the Arm 1 clean-reference test.",
    )
    p.add_argument(
        "--cfm-noise-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_CFM_NOISE_SEEDS),
        help="CFM noise seeds for Arm 1 (default: 101 102 103 104).",
    )
    p.add_argument(
        "--num-seeds",
        type=int,
        default=DEFAULT_NUM_SEEDS,
        help="Number of GPT sampling seeds per Arm 2 cell (default: 4 -> [42, 43, 44, 45]).",
    )
    p.add_argument(
        "--base-seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help="Base seed for baseline and Arm 2 seed sequence (default: 42).",
    )
    p.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "runs" / "p2_localize"),
        help="Output directory for WAVs and reports.",
    )
    p.add_argument(
        "--out-json",
        default=None,
        help="Path to write structured JSON report (default: <out-dir>/p2_localize_report.json).",
    )
    p.add_argument(
        "--out-md",
        default=None,
        help="Path to write Markdown summary table (default: <out-dir>/p2_localize_summary.md).",
    )
    p.add_argument("--profile", default="pc_16g", help="Hardware profile for SuccessTTSEngine.")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="IndexTTS2 model checkpoint directory.")
    p.add_argument("--indextts-repo-dir", default=DEFAULT_INDEXTTS_REPO, help="Upstream index-tts repo dir.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with CPU-only DryRunMockEngine (no GPU or model checkpoints required).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json) if args.out_json else (out_dir / "p2_localize_report.json")
    out_md = Path(args.out_md) if args.out_md else (out_dir / "p2_localize_summary.md")

    eval_path = resolve_eval_set_path(args.eval_set)
    samples, clean_ref = select_samples_and_clean_ref(
        eval_set_path=eval_path,
        sample_ids=args.sample_ids,
        clean_ref_wav=args.clean_ref_wav,
        dry_run=bool(args.dry_run),
    )
    if args.no_clean_ref:
        clean_ref = None

    if args.dry_run:
        engine: Any = DryRunMockEngine()
    else:
        engine = SuccessTTSEngine(
            profile=args.profile,
            model_dir=args.model_dir,
            indextts_repo_dir=args.indextts_repo_dir,
        )

    arm2_seeds = [int(args.base_seed) + i for i in range(max(1, int(args.num_seeds)))]
    report = run_localization(
        engine=engine,
        samples=samples,
        out_dir=out_dir,
        clean_ref_wav=clean_ref,
        cfm_noise_seeds=args.cfm_noise_seeds,
        arm2_seeds=arm2_seeds,
        baseline_seed=int(args.base_seed),
        dry_run=bool(args.dry_run),
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_text = render_markdown_summary(report)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"JSON report written to: {out_json}")
    print(f"Markdown summary written to: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
