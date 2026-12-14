#!/usr/bin/env python3
"""P2-2 Best-of-N Extreme-Emotion Ablation Benchmark for successTTS.

Evaluates 3 configurable arms across ``B_extreme`` (20 extreme-emotion lines) and
``C_control`` (12 calm/control lines):
  - ``baseline_t08``: single-pass synthesis at ``temperature=0.8``
  - ``single_t06``:   single-pass synthesis at ``temperature=0.6``
  - ``best4_t06``:    Best-of-4 micro-batched synthesis at ``temperature=0.6``
                      using ``successtts.selector.BestOfNRunner``

Outputs under ``--output-dir``:
  - ``baseline_t08/<sample_id>.wav``, ``single_t06/<sample_id>.wav``,
    ``best4_t06/<sample_id>.wav``
  - ``ablation_report.json`` (per-sample metrics, ``exported_codes_sha256``,
    ``all_failed``, DSP artifact metrics, wall time, lines/hour, optional Whisper CER)
  - ``summary.md`` (markdown comparison table per group & overall)

Single-holder VRAM rule:
  - When ``--whisper-model-dir`` is passed alongside TTS synthesis, the TTS engine
    is explicitly unloaded and CUDA/ROCm cache cleared BEFORE Whisper is loaded.
  - Supports ``--whisper-only`` to run Whisper ASR readback in a completely separate
    process pass against existing WAVs and ``ablation_report.json``.
  - Supports ``--dry-run`` (pure-CPU mock engine) for offline CLI verification.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.verify_parity_gate import (
    compute_cer,
    transcribe_wavs_with_whisper,
)
from successtts import (
    DEFAULT_SAMPLING_RATE,
    BestOfNRunner,
    DubbingJob,
    SelectorConfig,
    SuccessTTSEngine,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    compute_candidate_metrics,
    compute_codes_sha256,
    decode_wav_bytes_float32,
    encode_pcm16_wav_bytes,
)

DEFAULT_GROUPS: Tuple[str, ...] = ("B_extreme", "C_control")
DEFAULT_ARMS: Tuple[str, ...] = ("baseline_t08", "single_t06", "best4_t06")
SUPPORTED_ARMS: Dict[str, Dict[str, Any]] = {
    "baseline_t08": {"mode": "single", "temperature": 0.8},
    "single_t06": {"mode": "single", "temperature": 0.6},
    "best4_t06": {"mode": "best_of_n", "temperature": 0.6, "num_candidates": 4},
}


# ---------------------------------------------------------------------------
# Reference duration & JSONL sample loading
# ---------------------------------------------------------------------------


def get_wav_duration_s(wav_path: Optional[str]) -> Optional[float]:
    """Read duration in seconds from a WAV file on disk, or return None if unavailable."""
    if not wav_path:
        return None
    p = Path(wav_path)
    if not p.is_file():
        return None
    try:
        with wave.open(str(p), "rb") as wf:
            sr = int(wf.getframerate())
            n_frames = int(wf.getnframes())
        return (float(n_frames) / float(sr)) if sr > 0 else None
    except Exception:
        return None


def load_eval_jsonl(
    eval_jsonl: Path,
    groups: Sequence[str],
) -> List[Dict[str, Any]]:
    """Load and normalize eval samples filtered by ``groups`` preserving JSONL order."""
    wanted = {g.strip() for g in groups if g.strip()}
    samples: List[Dict[str, Any]] = []
    with eval_jsonl.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            group = str(row.get("group", "")).strip()
            if wanted and group not in wanted:
                continue
            sid = str(row.get("sample_id") or f"sample_{line_no:03d}")
            spk_wav = str(row.get("spk_wav") or row.get("spk_audio_prompt") or "")
            emo_wav = row.get("emo_wav") or row.get("emo_audio_prompt")
            orig_wav = row.get("orig_wav") or emo_wav
            emo_alpha_raw = row.get("default_emo_alpha", row.get("emo_alpha", 1.0))
            emo_alpha = float(emo_alpha_raw) if emo_alpha_raw is not None else 1.0
            ref_dur_s = get_wav_duration_s(str(orig_wav) if orig_wav else None)
            samples.append(
                {
                    "sample_id": sid,
                    "group": group,
                    "subgroup": str(row.get("subgroup", "")),
                    "text": str(row.get("text", "")),
                    "spk_audio_prompt": spk_wav,
                    "emo_audio_prompt": str(emo_wav) if emo_wav else None,
                    "orig_wav": str(orig_wav) if orig_wav else None,
                    "emo_alpha": emo_alpha,
                    "ref_dur_s": ref_dur_s,
                }
            )
    return samples


def build_dry_run_samples(groups: Sequence[str]) -> List[Dict[str, Any]]:
    """Generate deterministic synthetic samples for ``--dry-run`` when no JSONL is provided."""
    catalog: List[Dict[str, Any]] = [
        {
            "sample_id": "B01_kara_scream",
            "group": "B_extreme",
            "subgroup": "scream",
            "text": "爱丽丝！爱丽丝！不！",
            "spk_audio_prompt": "dry_run_spk_b01.wav",
            "emo_audio_prompt": "dry_run_emo_b01.wav",
            "orig_wav": None,
            "emo_alpha": 1.0,
            "ref_dur_s": 1.2,
        },
        {
            "sample_id": "B03_shout_clip_01",
            "group": "B_extreme",
            "subgroup": "shout",
            "text": "快躲开！那东西要爆炸了！",
            "spk_audio_prompt": "dry_run_spk_b03.wav",
            "emo_audio_prompt": "dry_run_emo_b03.wav",
            "orig_wav": None,
            "emo_alpha": 1.0,
            "ref_dur_s": 1.5,
        },
        {
            "sample_id": "B14_cry_sob_02",
            "group": "B_extreme",
            "subgroup": "cry",
            "text": "求求你，不要丢下我一个人……",
            "spk_audio_prompt": "dry_run_spk_b14.wav",
            "emo_audio_prompt": "dry_run_emo_b14.wav",
            "orig_wav": None,
            "emo_alpha": 0.8,
            "ref_dur_s": 1.6,
        },
        {
            "sample_id": "C01_short_01",
            "group": "C_control",
            "subgroup": "calm",
            "text": "今天天气不错，我们出发吧。",
            "spk_audio_prompt": "dry_run_spk_c01.wav",
            "emo_audio_prompt": "dry_run_emo_c01.wav",
            "orig_wav": None,
            "emo_alpha": 0.8,
            "ref_dur_s": 1.4,
        },
        {
            "sample_id": "C02_short_02",
            "group": "C_control",
            "subgroup": "calm",
            "text": "请把桌上的文件递给我。",
            "spk_audio_prompt": "dry_run_spk_c02.wav",
            "emo_audio_prompt": "dry_run_emo_c02.wav",
            "orig_wav": None,
            "emo_alpha": 0.8,
            "ref_dur_s": 1.3,
        },
    ]
    wanted = {g.strip() for g in groups if g.strip()}
    if not wanted:
        return catalog
    return [s for s in catalog if s["group"] in wanted]


# ---------------------------------------------------------------------------
# Pure-CPU dry-run mock engine (supports both synthesize & synthesize_batch)
# ---------------------------------------------------------------------------


class DryRunAblationEngine:
    """Deterministic CPU-only mock matching ``SuccessTTSEngine`` single + batch contracts."""

    def __init__(self, sampling_rate: int = DEFAULT_SAMPLING_RATE) -> None:
        self.sampling_rate = int(sampling_rate)
        self.batch_calls: List[int] = []
        self.single_calls: int = 0

    @staticmethod
    def _hash_int(payload: str) -> int:
        return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)

    def _synth_one(
        self,
        params: SynthesisParams,
        batch_size: int,
        batch_index: int,
        batch_seed: Optional[int],
    ) -> SynthesisResult:
        t0 = time.perf_counter()
        temp = float(params.temperature)
        seed = int(params.seed)
        emo_alpha = float(params.emo_alpha if params.emo_alpha is not None else 0.8)

        key = f"{params.text}|{params.spk_audio_prompt}|{temp:.3f}|{seed}|{batch_index}"
        rng = np.random.default_rng(self._hash_int(key))
        code_len = int(max(24, min(120, len(params.text) * 4 + int(rng.integers(-6, 7)))))
        codes = rng.integers(10, 4096, size=code_len, dtype=np.int64).tolist()
        exported = [codes]
        code_sha = compute_codes_sha256(exported)

        dur_s = max(0.4, min(2.2, code_len * 0.02))
        n = int(round(dur_s * self.sampling_rate))
        t = np.arange(n, dtype=np.float64) / float(self.sampling_rate)
        f0 = 200.0 + float(rng.uniform(0.0, 100.0))

        # Higher temperature injects more HF noise/bursts so t=0.6 & best4_t06 show realistic improvement
        is_extreme = ("B" in str(params.spk_audio_prompt)) or (emo_alpha >= 0.95)
        amp = 0.65 + (0.28 if (is_extreme and temp >= 0.75) else 0.12)
        wav = (
            0.65 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
        noise_scale = (0.14 if (is_extreme and temp >= 0.75) else 0.025) * (1.0 + 0.15 * batch_index)
        noise = rng.normal(0.0, 1.0, size=n)
        hp_noise = np.diff(noise, prepend=noise[0]) * 0.5
        wav_f32 = (amp * wav + noise_scale * hp_noise).astype(np.float32)

        pcm16, save_ev = apply_pre_pcm_peak_limit_v2(
            [wav_f32],
            sampling_rate=self.sampling_rate,
            interval_silence_ms=params.interval_silence_ms,
        )
        save_ev["hit_max_mel_tokens"] = False
        save_ev["code_len"] = code_len
        save_ev["segment_code_lens"] = [code_len]
        save_ev["code_sha256"] = code_sha
        save_ev["batch_size"] = int(batch_size)
        save_ev["batch_index"] = int(batch_index)
        save_ev["batch_seed"] = batch_seed
        if params.export_codes:
            save_ev["exported_codes"] = exported

        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=self.sampling_rate)
        if params.output_path:
            out_p = Path(params.output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(wav_bytes)

        elapsed = time.perf_counter() - t0
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sampling_rate=self.sampling_rate,
            duration=pcm16.shape[0] / float(self.sampling_rate),
            seed=seed,
            save_evidence=save_ev,
            timings={"gpu_total_s": elapsed},
        )

    def synthesize(self, params: SynthesisParams) -> SynthesisResult:
        self.single_calls += 1
        return self._synth_one(params, batch_size=1, batch_index=0, batch_seed=params.seed)

    def synthesize_batch(
        self,
        prepared_batch: Sequence[SynthesisParams],
        max_batch_size: Optional[int] = None,
    ) -> List[SynthesisResult]:
        items = list(prepared_batch)
        self.batch_calls.append(len(items))
        b_seed = items[0].seed if items else None
        return [
            self._synth_one(p, batch_size=len(items), batch_index=i, batch_seed=b_seed)
            for i, p in enumerate(items)
        ]


# ---------------------------------------------------------------------------
# Arm execution
# ---------------------------------------------------------------------------


def _run_single_arm(
    engine: Any,
    samples: Sequence[Dict[str, Any]],
    arm_name: str,
    temperature: float,
    arm_dir: Path,
    base_seed: int,
    repetition_penalty: Optional[float],
    selector_config: SelectorConfig,
) -> Dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    t_arm0 = time.perf_counter()

    for idx, sample in enumerate(samples):
        sid = sample["sample_id"]
        wav_out = arm_dir / f"{sid}.wav"
        params = SynthesisParams(
            text=sample["text"],
            spk_audio_prompt=sample["spk_audio_prompt"],
            emo_audio_prompt=sample["emo_audio_prompt"],
            emo_alpha=sample["emo_alpha"],  # Policy: preserve caller/sample emo_alpha
            repetition_penalty=repetition_penalty,
            seed=base_seed,
            do_sample=True,
            temperature=temperature,
            output_path=str(wav_out),
            export_codes=True,
        )
        t0 = time.perf_counter()
        res: SynthesisResult = engine.synthesize(params)
        wall_s = time.perf_counter() - t0

        ev = res.save_evidence or {}
        wav_arr, sr = decode_wav_bytes_float32(res.wav_bytes)
        preclamp_raw = ev.get("preclamp_peak_float")
        preclamp_peak = float(preclamp_raw) if preclamp_raw is not None else None
        hit_max = bool(ev.get("hit_max_mel_tokens", False))
        exported_codes = ev.get("exported_codes")
        codes_sha = (
            compute_codes_sha256(exported_codes)
            if exported_codes is not None
            else str(ev.get("code_sha256", ""))
        )

        m = compute_candidate_metrics(
            wav=wav_arr,
            sr=sr,
            ref_dur_s=sample.get("ref_dur_s"),
            hit_max_mel_tokens=hit_max,
            preclamp_peak=preclamp_peak,
            text=sample["text"],
            candidate_index=0,
            config=selector_config,
        )
        records.append(
            {
                "sample_id": sid,
                "group": sample["group"],
                "subgroup": sample["subgroup"],
                "text": sample["text"],
                "emo_alpha": sample["emo_alpha"],
                "ref_dur_s": sample.get("ref_dur_s"),
                "arm": arm_name,
                "temperature": temperature,
                "repetition_penalty": repetition_penalty,
                "seed": base_seed,
                "batch_seed": ev.get("batch_seed", base_seed),
                "wav_path": str(wav_out),
                "exported_codes_sha256": codes_sha,
                "all_failed": bool(m.hard_failed),
                "selected_index": 0 if not m.hard_failed else None,
                "best_fallback_index": 0 if m.hard_failed else None,
                "fail_reasons": list(m.fail_reasons),
                "duration_s": round(float(m.duration_s), 4),
                "dur_ratio": round(float(m.dur_ratio), 4) if m.dur_ratio is not None else None,
                "flatness_spikes": int(m.flatness_spikes),
                "hf_6_11k_ratio": round(float(m.hf_6_11k_ratio), 6),
                "preclamp_peak": round(float(m.preclamp_peak), 6) if m.preclamp_peak is not None else None,
                "clipping_ratio": round(float(m.clipping_ratio), 6),
                "hit_max_mel_tokens": bool(m.hit_max_mel_tokens),
                "dsp_penalty": round(float(m.dsp_penalty), 6) if np.isfinite(m.dsp_penalty) else None,
                "wall_time_s": round(float(wall_s), 4),
                "lines_per_hour": round(3600.0 / max(wall_s, 1e-6), 1),
                "whisper_transcript": None,
                "whisper_cer": None,
            }
        )

    arm_wall_s = time.perf_counter() - t_arm0
    return {
        "arm": arm_name,
        "mode": "single",
        "temperature": temperature,
        "num_candidates": 1,
        "total_wall_time_s": round(arm_wall_s, 4),
        "lines_per_hour": round((len(records) * 3600.0) / max(arm_wall_s, 1e-6), 1) if records else 0.0,
        "records": records,
    }


def _run_best_of_n_arm(
    engine: Any,
    samples: Sequence[Dict[str, Any]],
    arm_name: str,
    temperature: float,
    num_candidates: int,
    arm_dir: Path,
    base_seed: int,
    repetition_penalty: Optional[float],
    selector_config: SelectorConfig,
) -> Dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    runner = BestOfNRunner(
        engine=engine,
        config=selector_config,
        num_candidates=num_candidates,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
    )
    records: List[Dict[str, Any]] = []
    t_arm0 = time.perf_counter()

    for sample in samples:
        sid = sample["sample_id"]
        wav_out = arm_dir / f"{sid}.wav"
        job = DubbingJob(
            job_id=sid,
            text=sample["text"],
            spk_audio_prompt=sample["spk_audio_prompt"],
            emo_audio_prompt=sample["emo_audio_prompt"],
            emo_alpha=sample["emo_alpha"],  # Policy: preserve caller/sample emo_alpha
            repetition_penalty=repetition_penalty,
            seed=base_seed,
            output_path=str(wav_out),
        )
        t0 = time.perf_counter()
        sel = runner.run(job, ref_dur_s=sample.get("ref_dur_s"))
        wall_s = time.perf_counter() - t0

        wm = sel.winning_metrics
        if wm is None and sel.best_fallback_index is not None and sel.candidates:
            wm = next(
                (c for c in sel.candidates if c.candidate_index == sel.best_fallback_index),
                sel.candidates[0],
            )

        records.append(
            {
                "sample_id": sid,
                "group": sample["group"],
                "subgroup": sample["subgroup"],
                "text": sample["text"],
                "emo_alpha": sample["emo_alpha"],
                "ref_dur_s": sample.get("ref_dur_s"),
                "arm": arm_name,
                "temperature": temperature,
                "repetition_penalty": repetition_penalty,
                "seed": sel.seed if sel.seed is not None else base_seed,
                "batch_seed": sel.batch_seed if sel.batch_seed is not None else base_seed,
                "wav_path": str(wav_out) if (not sel.all_failed and wav_out.is_file()) else None,
                "exported_codes_sha256": sel.codes_sha256,
                "all_failed": bool(sel.all_failed),
                "selected_index": sel.selected_index,
                "best_fallback_index": sel.best_fallback_index,
                "fail_reasons": list(wm.fail_reasons) if wm is not None else [],
                "duration_s": round(float(wm.duration_s), 4) if wm is not None else 0.0,
                "dur_ratio": (
                    round(float(wm.dur_ratio), 4)
                    if (wm is not None and wm.dur_ratio is not None)
                    else None
                ),
                "flatness_spikes": int(wm.flatness_spikes) if wm is not None else 0,
                "hf_6_11k_ratio": round(float(wm.hf_6_11k_ratio), 6) if wm is not None else 0.0,
                "preclamp_peak": (
                    round(float(wm.preclamp_peak), 6)
                    if (wm is not None and wm.preclamp_peak is not None)
                    else None
                ),
                "clipping_ratio": round(float(wm.clipping_ratio), 6) if wm is not None else 0.0,
                "hit_max_mel_tokens": bool(wm.hit_max_mel_tokens) if wm is not None else False,
                "dsp_penalty": (
                    round(float(wm.dsp_penalty), 6)
                    if (wm is not None and np.isfinite(wm.dsp_penalty))
                    else None
                ),
                "wall_time_s": round(float(wall_s), 4),
                "lines_per_hour": round(3600.0 / max(wall_s, 1e-6), 1),
                "candidate_audit": sel.candidate_audit,
                "whisper_transcript": None,
                "whisper_cer": None,
            }
        )

    arm_wall_s = time.perf_counter() - t_arm0
    return {
        "arm": arm_name,
        "mode": "best_of_n",
        "temperature": temperature,
        "num_candidates": num_candidates,
        "total_wall_time_s": round(arm_wall_s, 4),
        "lines_per_hour": round((len(records) * 3600.0) / max(arm_wall_s, 1e-6), 1) if records else 0.0,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Whisper separate-pass readback (obeys single-holder VRAM rule)
# ---------------------------------------------------------------------------


def run_whisper_pass(
    report: Dict[str, Any],
    whisper_model_dir: str,
    device: str = "cuda:0",
    transcribe_fn: Optional[Callable[[Dict[str, Path], str, str], Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Transcribe all generated WAVs across all arms in a single Whisper model load."""
    fn = transcribe_fn if transcribe_fn is not None else transcribe_wavs_with_whisper
    wav_map: Dict[str, Path] = {}
    key_to_rec: Dict[str, Dict[str, Any]] = {}

    for arm_name, arm_data in report.get("arms", {}).items():
        for rec in arm_data.get("records", []):
            wp = rec.get("wav_path")
            if wp and Path(wp).is_file():
                k = f"{arm_name}::{rec['sample_id']}"
                wav_map[k] = Path(wp)
                key_to_rec[k] = rec

    if not wav_map:
        return report

    transcripts = fn(wav_map, whisper_model_dir, device)
    for k, rec in key_to_rec.items():
        hyp = transcripts.get(k)
        if hyp is not None:
            rec["whisper_transcript"] = hyp
            rec["whisper_cer"] = round(float(compute_cer(rec["text"], hyp)), 4)

    report["whisper_model_dir"] = whisper_model_dir
    return report


# ---------------------------------------------------------------------------
# Aggregation & Markdown summary
# ---------------------------------------------------------------------------


def _agg_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    flatness = [int(r.get("flatness_spikes", 0)) for r in records]
    hf = [float(r.get("hf_6_11k_ratio", 0.0)) for r in records]
    preclamp = [float(r["preclamp_peak"]) for r in records if r.get("preclamp_peak") is not None]
    wall = [float(r.get("wall_time_s", 0.0)) for r in records]
    cers = [float(r["whisper_cer"]) for r in records if r.get("whisper_cer") is not None]
    all_failed_n = sum(1 for r in records if r.get("all_failed"))
    hit_max_n = sum(1 for r in records if r.get("hit_max_mel_tokens"))
    total_wall = sum(wall)

    return {
        "n": n,
        "all_failed_count": all_failed_n,
        "hit_max_count": hit_max_n,
        "mean_flatness_spikes": round(float(np.mean(flatness)), 3),
        "max_flatness_spikes": int(max(flatness)),
        "nonzero_flatness_count": sum(1 for x in flatness if x > 0),
        "mean_hf_6_11k_ratio": round(float(np.mean(hf)), 5),
        "max_hf_6_11k_ratio": round(float(max(hf)), 5),
        "mean_preclamp_peak": round(float(np.mean(preclamp)), 4) if preclamp else None,
        "max_preclamp_peak": round(float(max(preclamp)), 4) if preclamp else None,
        "mean_wall_time_s": round(float(np.mean(wall)), 4),
        "lines_per_hour": round((n * 3600.0) / max(total_wall, 1e-6), 1),
        "median_whisper_cer": round(float(statistics.median(cers)), 4) if cers else None,
        "mean_whisper_cer": round(float(np.mean(cers)), 4) if cers else None,
    }


def compute_summary_stats(report: Dict[str, Any]) -> Dict[str, Any]:
    groups = list(report.get("groups", []))
    arm_names = list(report.get("arm_order", list(report.get("arms", {}).keys())))
    by_group: Dict[str, Dict[str, Any]] = {}
    for g in groups:
        by_group[g] = {}
        for arm_name in arm_names:
            recs = [
                r
                for r in report["arms"][arm_name]["records"]
                if r.get("group") == g
            ]
            by_group[g][arm_name] = _agg_records(recs)

    overall: Dict[str, Any] = {}
    for arm_name in arm_names:
        overall[arm_name] = _agg_records(report["arms"][arm_name]["records"])

    return {"by_group": by_group, "overall": overall}


def render_summary_markdown(report: Dict[str, Any]) -> str:
    summary = compute_summary_stats(report)
    arm_names = list(report.get("arm_order", list(report.get("arms", {}).keys())))
    groups = list(report.get("groups", []))

    lines: List[str] = [
        "# P2-2 Best-of-N Extreme-Emotion Ablation Summary",
        "",
        f"- **Profile**: `{report.get('profile')}`",
        f"- **Seed**: `{report.get('seed')}`",
        f"- **Groups**: `{', '.join(groups)}`",
        f"- **Arms**: `{', '.join(arm_names)}`",
        f"- **Dry Run**: `{report.get('dry_run', False)}`",
        f"- **Whisper Model**: `{report.get('whisper_model_dir') or 'disabled'}`",
        "",
    ]

    def _fmt(val: Any, digits: int = 4) -> str:
        if val is None:
            return "-"
        if isinstance(val, float):
            return f"{val:.{digits}f}"
        return str(val)

    def _append_table(title: str, stats_by_arm: Dict[str, Dict[str, Any]]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Arm | N | All-Failed | Hit-Max | Mean Flatness | Max Flatness | NonZero Flatness | "
            "Mean HF 6-11k | Mean Preclamp | Wall s/line | Lines/hr | Median CER |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm_name in arm_names:
            st = stats_by_arm.get(arm_name, {})
            if not st or st.get("n", 0) == 0:
                lines.append(f"| `{arm_name}` | 0 | - | - | - | - | - | - | - | - | - | - |")
                continue
            lines.append(
                f"| `{arm_name}` | {st['n']} | {st['all_failed_count']} | {st['hit_max_count']} | "
                f"{_fmt(st['mean_flatness_spikes'], 3)} | {st['max_flatness_spikes']} | "
                f"{st['nonzero_flatness_count']} | {_fmt(st['mean_hf_6_11k_ratio'], 4)} | "
                f"{_fmt(st['mean_preclamp_peak'], 4)} | {_fmt(st['mean_wall_time_s'], 3)} | "
                f"{_fmt(st['lines_per_hour'], 1)} | {_fmt(st['median_whisper_cer'], 4)} |"
            )
        lines.append("")

    for g in groups:
        _append_table(f"Group: {g}", summary["by_group"].get(g, {}))
    _append_table("Overall", summary["overall"])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P2-2 Best-of-N Extreme-Emotion Ablation Benchmark for successTTS."
    )
    parser.add_argument(
        "--eval-jsonl",
        type=str,
        default=None,
        help="Path to eval_set_48.jsonl (required unless --dry-run or --whisper-only).",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=list(DEFAULT_GROUPS),
        help="Eval groups to include (default: B_extreme C_control).",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default=",".join(DEFAULT_ARMS),
        help="Comma-separated arms to run (default: baseline_t08,single_t06,best4_t06).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="p2_ablation_out",
        help="Directory to store per-arm WAVs, ablation_report.json, and summary.md.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="IndexTTS2 checkpoint directory (defaults to $SUCCESSTTS_MODEL_DIR).",
    )
    parser.add_argument(
        "--indextts-repo",
        type=str,
        default=None,
        help="Upstream IndexTTS2 repository path (defaults to $INDEXTTS_REPO_DIR).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="pc_16g",
        help="Hardware profile name (default: pc_16g).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed (default: 42).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=4,
        help="Number of candidates N for best4_t06 arm (default: 4).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Optional repetition_penalty override (default: profile default).",
    )
    parser.add_argument(
        "--whisper-model-dir",
        type=str,
        default=None,
        help="Optional local HF Whisper model dir for separate-pass ASR CER readback.",
    )
    parser.add_argument(
        "--whisper-device",
        type=str,
        default="cuda:0",
        help="Device for Whisper readback pass (default: cuda:0).",
    )
    parser.add_argument(
        "--whisper-only",
        action="store_true",
        help="Skip TTS synthesis; run Whisper readback on existing WAVs and ablation_report.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with pure-CPU DryRunAblationEngine (no GPU / model weights required).",
    )
    return parser.parse_args(argv)


def _unload_engine(engine: Any) -> None:
    """Explicitly release TTS engine GPU memory before loading another model (single-holder VRAM rule)."""
    try:
        if hasattr(engine, "model") and engine.model is not None:
            engine.model = None
        if hasattr(engine, "spk_cache"):
            engine.spk_cache.clear()
        if hasattr(engine, "emo_cache"):
            engine.emo_cache.clear()
    except Exception:
        pass
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "ablation_report.json"
    summary_path = out_dir / "summary.md"

    if args.whisper_only:
        if not args.whisper_model_dir:
            raise ValueError("--whisper-only requires --whisper-model-dir.")
        if not report_path.is_file():
            raise FileNotFoundError(
                f"--whisper-only requires existing report at {report_path}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        run_whisper_pass(
            report,
            whisper_model_dir=args.whisper_model_dir,
            device=args.whisper_device,
        )
        report["summary"] = compute_summary_stats(report)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_path.write_text(render_summary_markdown(report), encoding="utf-8")
        print(f"[P2-2] Whisper-only pass complete. Updated {report_path} and {summary_path}")
        return 0

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arm_names:
        if a not in SUPPORTED_ARMS:
            raise ValueError(f"Unknown arm {a!r}. Supported: {sorted(SUPPORTED_ARMS.keys())}")

    if args.eval_jsonl:
        eval_path = Path(args.eval_jsonl)
        if not eval_path.is_file():
            raise FileNotFoundError(f"Eval JSONL not found: {eval_path}")
        samples = load_eval_jsonl(eval_path, args.groups)
    elif args.dry_run:
        samples = build_dry_run_samples(args.groups)
    else:
        raise ValueError("--eval-jsonl is required unless --dry-run is set.")

    if not samples:
        raise ValueError(f"No samples matched groups={args.groups}")

    selector_config = SelectorConfig()

    if args.dry_run:
        engine: Any = DryRunAblationEngine()
    else:
        model_dir = args.model_dir or os.environ.get("SUCCESSTTS_MODEL_DIR")
        indextts_repo = args.indextts_repo or os.environ.get("INDEXTTS_REPO_DIR")
        if not model_dir:
            raise ValueError("--model-dir (or $SUCCESSTTS_MODEL_DIR) is required for live synthesis.")
        engine = SuccessTTSEngine(
            model_dir=model_dir,
            indextts_repo_dir=indextts_repo,
            profile=args.profile,
        )
        engine.load()

    arms_results: Dict[str, Any] = {}
    for arm_name in arm_names:
        spec = SUPPORTED_ARMS[arm_name]
        arm_dir = out_dir / arm_name
        if spec["mode"] == "single":
            arms_results[arm_name] = _run_single_arm(
                engine=engine,
                samples=samples,
                arm_name=arm_name,
                temperature=float(spec["temperature"]),
                arm_dir=arm_dir,
                base_seed=int(args.seed),
                repetition_penalty=args.repetition_penalty,
                selector_config=selector_config,
            )
        else:
            n_cand = int(args.num_candidates)
            arms_results[arm_name] = _run_best_of_n_arm(
                engine=engine,
                samples=samples,
                arm_name=arm_name,
                temperature=float(spec["temperature"]),
                num_candidates=n_cand,
                arm_dir=arm_dir,
                base_seed=int(args.seed),
                repetition_penalty=args.repetition_penalty,
                selector_config=selector_config,
            )

    # Obey single-holder VRAM rule: release TTS engine BEFORE optional Whisper pass
    _unload_engine(engine)
    del engine

    report: Dict[str, Any] = {
        "schema_version": "p2_ablation_best_of_n_v1",
        "dry_run": bool(args.dry_run),
        "profile": str(args.profile),
        "seed": int(args.seed),
        "groups": list(args.groups),
        "arm_order": arm_names,
        "num_samples": len(samples),
        "whisper_model_dir": None,
        "arms": arms_results,
    }

    if args.whisper_model_dir and not args.dry_run:
        run_whisper_pass(
            report,
            whisper_model_dir=args.whisper_model_dir,
            device=args.whisper_device,
        )

    report["summary"] = compute_summary_stats(report)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(render_summary_markdown(report), encoding="utf-8")
    print(f"[P2-2] Ablation complete ({len(samples)} samples x {len(arm_names)} arms).")
    print(f"[P2-2] Report:  {report_path}")
    print(f"[P2-2] Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
