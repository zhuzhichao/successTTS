#!/usr/bin/env python3
"""P0/P1 3-Checkpoint Tensor Parity & ASR Readback Gate for successTTS.

Verifies mathematical & perceptual parity between B=1 and micro-batched B=N:
  - Checkpoint 1 (Greedy Discrete Codes):
      B=1 vs B=N greedy (do_sample=False, num_beams=1) code sequence equality,
      first_diverge_step, code length diff, and duration diff.
      Gate: max dur_diff <= 0.15s AND code_exact_match_rate >= 0.85 AND
      earliest_diverge_step != 0.
  - Checkpoint 2 (Injected B=1 Codes -> Batched 2nd GPT Latent Forward):
      Feed B=1's exact codes into both B=1 and B=N and compare per-sample
      GPT latent tensors (max_abs_diff, rel_l2, cosine_sim, is_padded).
      Gate: min_cosine_sim >= 0.99999 AND max_rel_l2 <= 2e-3 AND
      max_abs_diff < 0.03 (warn >= 0.01) AND unpadded max_abs_diff < 1e-3.
  - Checkpoint 3 (Injected B=1 Codes + Fixed Noise -> Batched CFM Mel & Waveform):
      With injected B=1 codes and identical per-sample seed, compare per-sample
      CFM mel tensors (max_abs_diff, mel_rmse, cosine_sim) and final waveforms
      (wav_rmse, dur_diff, sample_count_diff).
      Hard Gate (Mel-domain + duration/sample alignment):
        min_mel_cos >= 0.99995 AND max_mel_rmse <= 0.15 AND
        max_dur_diff == 0.0 AND sample_count_diff == 0.
      Diagnostic warning: wav_rmse >= 0.03 (BigVGAN GAN phase noise can approach
        ~0.03 even when mel_cos == 0.999999).
  - Checkpoint 4 (ASR Readback Gate, optional when --asr-model is set):
      Unload TTS from GPU, transcribe B=1 and B=N WAVs with local HF Whisper
      (language="zh"), verify zero crosstalk and transcript parity:
      - Deterministic mode (default): 0 crosstalk AND mean char_sim >= 0.90 AND
        non-exempt min_sim >= 0.65.
      - Sampling mode (--sampling-gate): 0 crosstalk AND median capped CER
        (min(cer, 1.0)) of B=N <= B=1 + 0.05.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.bench_microbatch import (
    DEFAULT_EVAL_SET,
    DEFAULT_INDEXTTS_REPO,
    DEFAULT_MODEL_DIR,
    _find_first_code_divergence,
    decode_wav_float32,
    load_eval_samples,
)
from successtts import (
    DEFAULT_SAMPLING_RATE,
    LengthBucketBatcher,
    SuccessTTSEngine,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
    get_profile,
)

# ---------------------------------------------------------------------------
# Eval-set normalization helpers
# ---------------------------------------------------------------------------


def normalize_eval_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize eval JSONL rows accepting id/sample_id, ref_wav/spk_wav/spk_audio_prompt, etc."""
    normalized: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        auto_sid = f"sample_{idx:03d}"
        raw_sid = row.get("sample_id")
        if row.get("id") is not None and (raw_sid is None or raw_sid == auto_sid):
            sid = str(row["id"])
        else:
            sid = str(raw_sid if raw_sid is not None else auto_sid)

        spk_prompt = (
            row.get("spk_audio_prompt")
            or row.get("spk_wav")
            or row.get("ref_wav")
            or ""
        )
        emo_prompt = row.get("emo_audio_prompt") or row.get("emo_wav") or None
        emo_alpha = (
            row["emo_alpha"]
            if row.get("emo_alpha") is not None
            else row.get("default_emo_alpha")
        )
        norm_row = dict(row)
        norm_row["sample_id"] = sid
        norm_row["text"] = str(row.get("text", ""))
        norm_row["spk_audio_prompt"] = str(spk_prompt)
        norm_row["emo_audio_prompt"] = str(emo_prompt) if emo_prompt else None
        norm_row["emo_alpha"] = float(emo_alpha) if emo_alpha is not None else None
        normalized.append(norm_row)
    return normalized


def build_greedy_params_list(
    samples: Sequence[Dict[str, Any]],
    seed: int = 42,
    export_codes: bool = True,
    injected_codes_by_id: Optional[Dict[str, List[List[int]]]] = None,
) -> List[Tuple[str, SynthesisParams]]:
    """Build greedy (do_sample=False, num_beams=1) SynthesisParams pairs."""
    pairs: List[Tuple[str, SynthesisParams]] = []
    for row in samples:
        sid = str(row["sample_id"])
        inj = injected_codes_by_id.get(sid) if injected_codes_by_id is not None else None
        params = SynthesisParams(
            text=str(row["text"]),
            spk_audio_prompt=str(row["spk_audio_prompt"]),
            emo_audio_prompt=row.get("emo_audio_prompt"),
            emo_alpha=row.get("emo_alpha"),
            num_beams=1,
            seed=int(seed),
            do_sample=False,
            export_codes=bool(export_codes),
            injected_codes=inj,
        )
        pairs.append((sid, params))
    return pairs


# ---------------------------------------------------------------------------
# Tensor & Checkpoint 1 / 2 / 3 comparison & gating
# ---------------------------------------------------------------------------


def _to_numpy_float32(tensor_or_arr: Any) -> np.ndarray:
    if hasattr(tensor_or_arr, "detach") and callable(tensor_or_arr.detach):
        return tensor_or_arr.detach().cpu().float().numpy()
    return np.asarray(tensor_or_arr, dtype=np.float32)


def compute_tensor_parity(base: np.ndarray, cand: np.ndarray) -> Dict[str, Any]:
    """Compute max_abs_diff, cosine_sim, rel_l2, and rmse between two float32 numpy arrays."""
    a = np.asarray(base, dtype=np.float32)
    b = np.asarray(cand, dtype=np.float32)
    shape_match = tuple(a.shape) == tuple(b.shape)
    if not shape_match:
        return {
            "shape_match": False,
            "base_shape": list(a.shape),
            "cand_shape": list(b.shape),
            "max_abs_diff": float("inf"),
            "cosine_sim": 0.0,
            "rel_l2": float("inf"),
            "rmse": float("inf"),
        }
    if a.size == 0:
        return {
            "shape_match": True,
            "base_shape": list(a.shape),
            "cand_shape": list(b.shape),
            "max_abs_diff": 0.0,
            "cosine_sim": 1.0,
            "rel_l2": 0.0,
            "rmse": 0.0,
        }
    diff = b - a
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(fa))
    nb = float(np.linalg.norm(fb))
    rel_l2 = float(np.linalg.norm(fb - fa) / (na + 1e-12))
    if na == 0.0 and nb == 0.0:
        cos_sim = 1.0
    elif na == 0.0 or nb == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float(np.dot(fa, fb) / (na * nb))
        cos_sim = max(-1.0, min(1.0, cos_sim))
    return {
        "shape_match": True,
        "base_shape": list(a.shape),
        "cand_shape": list(b.shape),
        "max_abs_diff": max_abs,
        "cosine_sim": cos_sim,
        "rel_l2": rel_l2,
        "rmse": rmse,
    }


def evaluate_checkpoint1_codes(
    b1_results: Dict[str, SynthesisResult],
    bn_results: Dict[str, SynthesisResult],
    max_dur_diff_s: float = 0.15,
    min_exact_match_rate: float = 0.85,
) -> Dict[str, Any]:
    """Checkpoint 1: Greedy discrete codes & duration parity."""
    per_sample: List[Dict[str, Any]] = []
    failures: List[str] = []
    exact_matches = 0
    compared_codes = 0
    dur_diffs: List[float] = []
    earliest_diverge: Optional[int] = None

    for sid, base_res in b1_results.items():
        cand_res = bn_results.get(sid)
        if cand_res is None:
            failures.append(f"CP1 missing B=N result for {sid}")
            continue
        if base_res.duration <= 0.0 or len(base_res.wav_bytes) <= 44:
            failures.append(f"CP1 empty B=1 WAV for {sid}")
        if cand_res.duration <= 0.0 or len(cand_res.wav_bytes) <= 44:
            failures.append(f"CP1 empty B=N WAV for {sid}")

        dur_diff = abs(float(cand_res.duration) - float(base_res.duration))
        dur_diffs.append(dur_diff)
        if dur_diff > float(max_dur_diff_s):
            failures.append(
                f"CP1 {sid}: dur_diff={dur_diff:.4f}s > {max_dur_diff_s:.4f}s "
                f"(B=1={base_res.duration:.4f}s, B=N={cand_res.duration:.4f}s)"
            )

        base_codes = (base_res.save_evidence or {}).get("exported_codes")
        cand_codes = (cand_res.save_evidence or {}).get("exported_codes")
        code_exact = False
        first_diverge_step: Optional[int] = None
        diverge_seg: Optional[int] = None
        base_code_len = sum(len(s) for s in base_codes) if base_codes is not None else 0
        cand_code_len = sum(len(s) for s in cand_codes) if cand_codes is not None else 0
        code_len_diff = abs(cand_code_len - base_code_len)

        if base_codes is not None and cand_codes is not None:
            compared_codes += 1
            div = _find_first_code_divergence(base_codes, cand_codes)
            if div is None:
                code_exact = True
                exact_matches += 1
            else:
                diverge_seg, first_diverge_step, _, _ = div
                if earliest_diverge is None or first_diverge_step < earliest_diverge:
                    earliest_diverge = int(first_diverge_step)
        else:
            failures.append(f"CP1 {sid}: missing exported_codes in save_evidence")

        per_sample.append(
            {
                "sample_id": sid,
                "b1_duration_s": round(float(base_res.duration), 4),
                "bn_duration_s": round(float(cand_res.duration), 4),
                "dur_diff_s": round(dur_diff, 4),
                "base_code_len": int(base_code_len),
                "cand_code_len": int(cand_code_len),
                "code_len_diff": int(code_len_diff),
                "code_exact_match": bool(code_exact),
                "diverge_segment": diverge_seg,
                "first_diverge_step": first_diverge_step,
            }
        )

    exact_match_rate = float(exact_matches / compared_codes) if compared_codes > 0 else 0.0
    if compared_codes == 0:
        failures.append("CP1: no samples with exported_codes compared")
    elif exact_match_rate < float(min_exact_match_rate):
        failures.append(
            f"CP1: exact_match_rate={exact_match_rate:.4f} < {min_exact_match_rate:.4f} "
            f"(earliest_diverge_step={earliest_diverge})"
        )
    if earliest_diverge == 0:
        failures.append(
            "CP1: earliest_diverge_step == 0 (step-0 divergence indicates a systemic conditioning/masking bug)"
        )

    return {
        "name": "checkpoint1_greedy_codes",
        "passed": len(failures) == 0,
        "thresholds": {
            "max_dur_diff_s": float(max_dur_diff_s),
            "min_exact_match_rate": float(min_exact_match_rate),
            "forbid_step0_divergence": True,
        },
        "num_samples": len(b1_results),
        "compared_codes": int(compared_codes),
        "exact_matches": int(exact_matches),
        "exact_match_rate": round(exact_match_rate, 6),
        "earliest_diverge_step": earliest_diverge,
        "max_dur_diff_s": round(float(max(dur_diffs)) if dur_diffs else 0.0, 6),
        "mean_dur_diff_s": round(float(np.mean(dur_diffs)) if dur_diffs else 0.0, 6),
        "failures": failures,
        "per_sample": per_sample,
    }


def evaluate_checkpoint2_latent(
    b1_latents: Dict[str, List[np.ndarray]],
    bn_latents: Dict[str, List[np.ndarray]],
    min_cosine_sim: float = 0.99999,
    max_rel_l2_limit: float = 2e-3,
    max_abs_diff_limit: float = 0.03,
    max_abs_diff_warn: float = 0.01,
    unpadded_max_abs_diff_limit: float = 1e-3,
    is_padded_by_id: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Checkpoint 2: Injected B=1 codes -> Batched 2nd GPT latent forward parity."""
    per_sample: List[Dict[str, Any]] = []
    failures: List[str] = []
    warnings_list: List[str] = []
    min_cos_all = 1.0
    max_rel_l2_all = 0.0
    max_abs_all = 0.0
    max_unpadded_abs_all = 0.0

    if not b1_latents:
        failures.append("CP2: no B=1 latents captured")

    for sid, b1_segs in b1_latents.items():
        bn_segs = bn_latents.get(sid)
        if bn_segs is None:
            failures.append(f"CP2 {sid}: missing B=N latent")
            continue
        if len(b1_segs) != len(bn_segs) or len(b1_segs) == 0:
            failures.append(
                f"CP2 {sid}: segment count mismatch (B=1={len(b1_segs)}, B=N={len(bn_segs)})"
            )
            continue

        sample_max_abs = 0.0
        sample_min_cos = 1.0
        sample_max_rel_l2 = 0.0
        sample_shape_ok = True
        for seg_idx, (t1, tn) in enumerate(zip(b1_segs, bn_segs)):
            metrics = compute_tensor_parity(t1, tn)
            if not metrics["shape_match"]:
                sample_shape_ok = False
                failures.append(
                    f"CP2 {sid} seg[{seg_idx}]: latent shape mismatch "
                    f"B=1={metrics['base_shape']} vs B=N={metrics['cand_shape']}"
                )
            sample_max_abs = max(sample_max_abs, float(metrics["max_abs_diff"]))
            sample_min_cos = min(sample_min_cos, float(metrics["cosine_sim"]))
            sample_max_rel_l2 = max(sample_max_rel_l2, float(metrics["rel_l2"]))

        min_cos_all = min(min_cos_all, sample_min_cos)
        max_rel_l2_all = max(max_rel_l2_all, sample_max_rel_l2)
        max_abs_all = max(max_abs_all, sample_max_abs)

        is_padded: Optional[bool] = (
            bool(is_padded_by_id.get(sid, False)) if is_padded_by_id is not None else None
        )
        if is_padded is False:
            max_unpadded_abs_all = max(max_unpadded_abs_all, sample_max_abs)

        if sample_shape_ok:
            if sample_min_cos < float(min_cosine_sim):
                failures.append(
                    f"CP2 {sid}: latent cosine_sim={sample_min_cos:.8f} < {min_cosine_sim:.8f}"
                )
            if sample_max_rel_l2 > float(max_rel_l2_limit):
                failures.append(
                    f"CP2 {sid}: latent rel_l2={sample_max_rel_l2:.6f} > {max_rel_l2_limit:.6f}"
                )
            if is_padded is False and sample_max_abs >= float(unpadded_max_abs_diff_limit):
                failures.append(
                    f"CP2 {sid}: unpadded latent max_abs_diff={sample_max_abs:.6f} >= {unpadded_max_abs_diff_limit:.6f}"
                )
            if sample_max_abs >= float(max_abs_diff_limit):
                failures.append(
                    f"CP2 {sid}: latent max_abs_diff={sample_max_abs:.6f} >= {max_abs_diff_limit:.6f}"
                )
            elif sample_max_abs >= float(max_abs_diff_warn):
                warnings_list.append(
                    f"CP2 {sid}: latent max_abs_diff={sample_max_abs:.6f} >= warn {max_abs_diff_warn:.6f} "
                    f"(is_padded={is_padded})"
                )

        per_sample.append(
            {
                "sample_id": sid,
                "num_segments": len(b1_segs),
                "shape_match": sample_shape_ok,
                "is_padded": is_padded,
                "cosine_sim": round(sample_min_cos, 8),
                "rel_l2": round(sample_max_rel_l2, 8) if np.isfinite(sample_max_rel_l2) else None,
                "max_abs_diff": round(sample_max_abs, 8) if np.isfinite(sample_max_abs) else None,
            }
        )

    return {
        "name": "checkpoint2_gpt_latent",
        "passed": len(failures) == 0,
        "thresholds": {
            "min_cosine_sim": float(min_cosine_sim),
            "max_rel_l2_limit": float(max_rel_l2_limit),
            "max_abs_diff_limit": float(max_abs_diff_limit),
            "max_abs_diff_warn": float(max_abs_diff_warn),
            "unpadded_max_abs_diff_limit": float(unpadded_max_abs_diff_limit),
        },
        "num_samples": len(b1_latents),
        "min_cosine_sim": round(min_cos_all, 8),
        "max_rel_l2": round(max_rel_l2_all, 8) if np.isfinite(max_rel_l2_all) else None,
        "max_abs_diff": round(max_abs_all, 8) if np.isfinite(max_abs_all) else None,
        "max_unpadded_abs_diff": (
            round(max_unpadded_abs_all, 8) if np.isfinite(max_unpadded_abs_all) else None
        ),
        "warnings": warnings_list,
        "failures": failures,
        "per_sample": per_sample,
    }


def evaluate_checkpoint3_cfm_and_wav(
    b1_mels: Dict[str, List[np.ndarray]],
    bn_mels: Dict[str, List[np.ndarray]],
    b1_results: Dict[str, SynthesisResult],
    bn_results: Dict[str, SynthesisResult],
    min_mel_cosine_sim: float = 0.99995,
    max_mel_rmse: float = 0.15,
    max_wav_rmse_warn: float = 0.03,
    max_dur_diff_s: float = 0.0,
) -> Dict[str, Any]:
    """Checkpoint 3: Injected B=1 codes + fixed noise -> Batched CFM mel & waveform parity."""
    per_sample: List[Dict[str, Any]] = []
    failures: List[str] = []
    warnings_list: List[str] = []
    max_wav_rmse_all = 0.0
    max_dur_diff_all = 0.0
    max_sample_count_diff_all = 0
    min_mel_cos_all = 1.0
    max_mel_abs_all = 0.0
    max_mel_rmse_all = 0.0

    if not b1_results:
        failures.append("CP3: no B=1 results to compare")

    for sid, base_res in b1_results.items():
        cand_res = bn_results.get(sid)
        if cand_res is None:
            failures.append(f"CP3 {sid}: missing B=N result")
            continue

        dur_diff = abs(float(cand_res.duration) - float(base_res.duration))
        max_dur_diff_all = max(max_dur_diff_all, dur_diff)
        if dur_diff > float(max_dur_diff_s):
            failures.append(
                f"CP3 {sid}: dur_diff={dur_diff:.6f}s > {max_dur_diff_s:.6f}s "
                f"(B=1={base_res.duration:.6f}s, B=N={cand_res.duration:.6f}s)"
            )

        w_base, _ = decode_wav_float32(base_res.wav_bytes)
        w_cand, _ = decode_wav_float32(cand_res.wav_bytes)
        sample_count_diff = abs(int(w_cand.shape[0]) - int(w_base.shape[0]))
        max_sample_count_diff_all = max(max_sample_count_diff_all, sample_count_diff)
        if sample_count_diff != 0:
            failures.append(
                f"CP3 {sid}: wav sample count mismatch B=1={w_base.shape[0]} vs B=N={w_cand.shape[0]} "
                f"(sample_count_diff={sample_count_diff})"
            )
            n = min(w_base.shape[0], w_cand.shape[0])
            wav_rmse = (
                float(np.sqrt(np.mean((w_cand[:n] - w_base[:n]) ** 2)))
                if n > 0
                else float("inf")
            )
        elif w_base.size == 0:
            wav_rmse = 0.0
        else:
            diff = w_cand - w_base
            wav_rmse = float(np.sqrt(np.mean(diff * diff)))

        max_wav_rmse_all = max(max_wav_rmse_all, wav_rmse)
        if wav_rmse >= float(max_wav_rmse_warn):
            warnings_list.append(
                f"CP3 {sid}: wav_rmse={wav_rmse:.6f} >= warn {max_wav_rmse_warn:.6f} "
                f"(diagnostic; BigVGAN phase noise)"
            )

        # Mel comparison (hard gate on min_mel_cosine_sim + max_mel_rmse + shape sanity)
        b1_mel_segs = b1_mels.get(sid) or []
        bn_mel_segs = bn_mels.get(sid) or []
        sample_mel_max_abs = 0.0
        sample_mel_min_cos = 1.0
        sample_mel_max_rmse = 0.0
        mel_compared = False
        if b1_mel_segs and bn_mel_segs and len(b1_mel_segs) == len(bn_mel_segs):
            mel_compared = True
            for seg_idx, (m1, mn) in enumerate(zip(b1_mel_segs, bn_mel_segs)):
                m_metrics = compute_tensor_parity(m1, mn)
                if not m_metrics["shape_match"]:
                    failures.append(
                        f"CP3 {sid} seg[{seg_idx}]: mel shape mismatch "
                        f"B=1={m_metrics['base_shape']} vs B=N={m_metrics['cand_shape']}"
                    )
                sample_mel_max_abs = max(sample_mel_max_abs, float(m_metrics["max_abs_diff"]))
                sample_mel_min_cos = min(sample_mel_min_cos, float(m_metrics["cosine_sim"]))
                sample_mel_max_rmse = max(sample_mel_max_rmse, float(m_metrics["rmse"]))
            min_mel_cos_all = min(min_mel_cos_all, sample_mel_min_cos)
            max_mel_abs_all = max(max_mel_abs_all, sample_mel_max_abs)
            max_mel_rmse_all = max(max_mel_rmse_all, sample_mel_max_rmse)
            if sample_mel_min_cos < float(min_mel_cosine_sim):
                failures.append(
                    f"CP3 {sid}: mel_cosine_sim={sample_mel_min_cos:.8f} < {min_mel_cosine_sim:.8f}"
                )
            if sample_mel_max_rmse > float(max_mel_rmse):
                failures.append(
                    f"CP3 {sid}: mel_rmse={sample_mel_max_rmse:.6f} > {max_mel_rmse:.6f}"
                )
        else:
            failures.append(
                f"CP3 {sid}: missing or mismatched mel segments (B=1={len(b1_mel_segs)}, B=N={len(bn_mel_segs)})"
            )

        per_sample.append(
            {
                "sample_id": sid,
                "dur_diff_s": round(dur_diff, 6),
                "sample_count_diff": int(sample_count_diff),
                "wav_rmse": round(wav_rmse, 8) if np.isfinite(wav_rmse) else None,
                "mel_compared": mel_compared,
                "mel_cosine_sim": round(sample_mel_min_cos, 8) if mel_compared else None,
                "mel_rmse": (
                    round(sample_mel_max_rmse, 8)
                    if (mel_compared and np.isfinite(sample_mel_max_rmse))
                    else None
                ),
                "mel_max_abs_diff": (
                    round(sample_mel_max_abs, 8)
                    if (mel_compared and np.isfinite(sample_mel_max_abs))
                    else None
                ),
            }
        )

    return {
        "name": "checkpoint3_cfm_mel_and_wav",
        "passed": len(failures) == 0,
        "thresholds": {
            "min_mel_cosine_sim": float(min_mel_cosine_sim),
            "max_mel_rmse": float(max_mel_rmse),
            "max_wav_rmse_warn": float(max_wav_rmse_warn),
            "max_dur_diff_s": float(max_dur_diff_s),
            "max_sample_count_diff": 0,
        },
        "num_samples": len(b1_results),
        "max_wav_rmse": round(max_wav_rmse_all, 8) if np.isfinite(max_wav_rmse_all) else None,
        "max_dur_diff_s": round(max_dur_diff_all, 6),
        "max_sample_count_diff": int(max_sample_count_diff_all),
        "min_mel_cosine_sim": round(min_mel_cos_all, 8),
        "max_mel_rmse": round(max_mel_rmse_all, 8) if np.isfinite(max_mel_rmse_all) else None,
        "max_mel_abs_diff": round(max_mel_abs_all, 8) if np.isfinite(max_mel_abs_all) else None,
        "warnings": warnings_list,
        "failures": failures,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# Engine intermediate capture hooks (no production hot-path pollution)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def capture_engine_intermediates(
    engine: SuccessTTSEngine,
    segment_plan: Sequence[Tuple[str, int, int]],
) -> Iterator[Tuple[Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]]:
    """Temporarily hook ``s2mel.models['gpt_layer']`` and ``model.bigvgan`` to capture
    per-segment GPT latents and CFM mels in ``segment_plan`` order.

    ``segment_plan`` is a flat sequence of ``(sample_id, seg_idx, code_len)`` matching
    the exact order in which segments are processed by ``synthesize_raw_segments`` or
    ``synthesize_raw_segments_batch``.
    """
    latents_by_id: Dict[str, List[np.ndarray]] = {}
    mels_by_id: Dict[str, List[np.ndarray]] = {}

    latent_cursor = [0]
    mel_cursor = [0]

    def _record_latent(latent_tensor: Any) -> None:
        arr = _to_numpy_float32(latent_tensor)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        bsz = int(arr.shape[0])
        for i in range(bsz):
            idx = latent_cursor[0]
            if idx >= len(segment_plan):
                break
            sid, _seg_idx, code_len = segment_plan[idx]
            latent_cursor[0] += 1
            valid_len = min(int(code_len), int(arr.shape[1]))
            latents_by_id.setdefault(sid, []).append(np.ascontiguousarray(arr[i, :valid_len, :]))

    def _record_mel(mel_tensor: Any) -> None:
        arr = _to_numpy_float32(mel_tensor)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        idx = mel_cursor[0]
        if idx < len(segment_plan):
            sid, _seg_idx, _code_len = segment_plan[idx]
            mel_cursor[0] += 1
            mels_by_id.setdefault(sid, []).append(np.ascontiguousarray(arr))

    model = engine.model
    s2mel_models = getattr(getattr(model, "s2mel", None), "models", None)
    gpt_layer = s2mel_models["gpt_layer"] if (s2mel_models is not None and "gpt_layer" in s2mel_models) else None
    bigvgan = getattr(model, "bigvgan", None)

    handles: List[Any] = []
    restore_fns: List[Callable[[], None]] = []

    try:
        try:
            import torch.nn as nn  # type: ignore
        except Exception:
            nn = None  # type: ignore

        if gpt_layer is not None:
            if nn is not None and isinstance(gpt_layer, nn.Module):
                def _gpt_pre_hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
                    if inputs:
                        _record_latent(inputs[0])

                handles.append(gpt_layer.register_forward_pre_hook(_gpt_pre_hook))
            else:
                orig_gpt_layer = gpt_layer

                def _wrapped_gpt_layer(x: Any, *args: Any, **kwargs: Any) -> Any:
                    _record_latent(x)
                    return orig_gpt_layer(x, *args, **kwargs)

                s2mel_models["gpt_layer"] = _wrapped_gpt_layer
                restore_fns.append(lambda: s2mel_models.__setitem__("gpt_layer", orig_gpt_layer))

        if bigvgan is not None:
            if nn is not None and isinstance(bigvgan, nn.Module):
                def _bigvgan_pre_hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
                    if inputs:
                        _record_mel(inputs[0])

                handles.append(bigvgan.register_forward_pre_hook(_bigvgan_pre_hook))
            else:
                orig_bigvgan = bigvgan

                def _wrapped_bigvgan(x: Any, *args: Any, **kwargs: Any) -> Any:
                    _record_mel(x)
                    return orig_bigvgan(x, *args, **kwargs)

                model.bigvgan = _wrapped_bigvgan
                restore_fns.append(lambda: setattr(model, "bigvgan", orig_bigvgan))

        yield latents_by_id, mels_by_id
    finally:
        for h in handles:
            h.remove()
        for fn in reversed(restore_fns):
            fn()


def _encode_raw_segments_to_result(
    raw_segments: Sequence[np.ndarray],
    params: SynthesisParams,
    extra_evidence: Dict[str, Any],
    timings: Dict[str, float],
    infer_v2_sha256: str = "",
) -> SynthesisResult:
    pcm16, save_evidence = apply_pre_pcm_peak_limit_v2(
        raw_segments,
        sampling_rate=DEFAULT_SAMPLING_RATE,
        interval_silence_ms=params.interval_silence_ms,
    )
    save_evidence["infer_v2_sha256"] = infer_v2_sha256
    save_evidence.update(extra_evidence)
    wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=DEFAULT_SAMPLING_RATE)
    duration = pcm16.shape[0] / float(DEFAULT_SAMPLING_RATE)
    return SynthesisResult(
        wav_bytes=wav_bytes,
        sampling_rate=DEFAULT_SAMPLING_RATE,
        duration=duration,
        seed=params.seed,
        save_evidence=save_evidence,
        timings=dict(timings),
    )


def _compute_batch_padding_flags(
    engine: SuccessTTSEngine,
    batch: Sequence[Tuple[str, SynthesisParams]],
    results_by_id: Dict[str, SynthesisResult],
    capture_codes_by_id: Optional[Dict[str, List[List[int]]]] = None,
) -> Dict[str, bool]:
    """Determine whether each sample in a micro-batch underwent right/left padding.

    A sample in a ``len(batch) == 1`` batch is never padded. In a ``len(batch) > 1``
    batch, a sample is marked ``is_padded=True`` if its speaker/emotion conditioning
    length, text length, or code length is strictly shorter than the batch maximum.
    """
    if len(batch) <= 1:
        return {sid: False for sid, _ in batch}

    from successtts.engine import _file_cache_key

    spk_lens: List[int] = []
    emo_lens: List[int] = []
    text_lens: List[int] = []
    code_lens: List[int] = []

    for sid, params in batch:
        # Speaker & emotion conditioning lengths (dim 1 of cached [1, T, D] tensors)
        spk_key = _file_cache_key(params.spk_audio_prompt)
        spk_entry = engine.spk_cache.get(spk_key) if hasattr(engine, "spk_cache") else None
        spk_len = int(spk_entry[0].shape[1]) if (spk_entry is not None and spk_entry[0].ndim >= 2) else 0
        spk_lens.append(spk_len)

        if params.emo_audio_prompt:
            emo_key = _file_cache_key(params.emo_audio_prompt)
            if emo_key == spk_key:
                emo_len = spk_len
            else:
                emo_entry = engine.emo_cache.get(emo_key) if hasattr(engine, "emo_cache") else None
                emo_len = int(emo_entry.shape[1]) if (emo_entry is not None and emo_entry.ndim >= 2) else spk_len
        else:
            emo_len = spk_len
        emo_lens.append(emo_len)

        text_lens.append(len(params.text.strip()))

        if capture_codes_by_id is not None and sid in capture_codes_by_id:
            segs = capture_codes_by_id[sid]
            code_len = max((len(s) for s in segs), default=0)
        else:
            res = results_by_id.get(sid)
            seg_lens = (res.save_evidence or {}).get("segment_code_lens") if res is not None else None
            code_len = max((int(x) for x in seg_lens), default=0) if seg_lens else 0
        code_lens.append(code_len)

    max_spk = max(spk_lens) if spk_lens else 0
    max_emo = max(emo_lens) if emo_lens else 0
    max_text = max(text_lens) if text_lens else 0
    max_code = max(code_lens) if code_lens else 0

    flags: Dict[str, bool] = {}
    for idx, (sid, _) in enumerate(batch):
        padded = (
            (max_spk > 0 and spk_lens[idx] < max_spk)
            or (max_emo > 0 and emo_lens[idx] < max_emo)
            or (max_text > 0 and text_lens[idx] < max_text)
            or (max_code > 0 and code_lens[idx] < max_code)
        )
        flags[sid] = bool(padded)
    return flags


def run_batch_with_capture(
    engine: SuccessTTSEngine,
    sample_pairs: Sequence[Tuple[str, SynthesisParams]],
    batch_size: int,
    max_len_ratio: float = 1.5,
    capture_codes_by_id: Optional[Dict[str, List[List[int]]]] = None,
    is_padded_out: Optional[Dict[str, bool]] = None,
) -> Tuple[Dict[str, SynthesisResult], Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]:
    """Run B=1 or B=N synthesis, optionally capturing GPT latents & CFM mels when ``capture_codes_by_id`` is given."""
    batcher: LengthBucketBatcher[Tuple[str, SynthesisParams]] = LengthBucketBatcher(
        max_batch_size=int(batch_size),
        max_len_ratio=float(max_len_ratio),
    )
    batches = batcher.batch(
        sample_pairs,
        length_fn=lambda pair: max(1, len(pair[1].text.strip())),
    )

    results_by_id: Dict[str, SynthesisResult] = {}
    all_latents: Dict[str, List[np.ndarray]] = {}
    all_mels: Dict[str, List[np.ndarray]] = {}
    sha = getattr(engine, "infer_v2_sha256", "")

    for batch in batches:
        params_batch = [pair[1] for pair in batch]
        segment_plan: List[Tuple[str, int, int]] = []
        if capture_codes_by_id is not None:
            for sid, _ in batch:
                segs = capture_codes_by_id.get(sid) or []
                for seg_idx, code_seq in enumerate(segs):
                    segment_plan.append((sid, seg_idx, len(code_seq)))

        cm = (
            capture_engine_intermediates(engine, segment_plan)
            if capture_codes_by_id is not None
            else contextlib.nullcontext(({}, {}))
        )
        with cm as (batch_latents, batch_mels):
            if int(batch_size) <= 1 or len(batch) == 1:
                for sid, params in batch:
                    ev: Dict[str, Any] = {}
                    raw_segs, timings = engine.synthesize_raw_segments(params, evidence_out=ev)
                    results_by_id[sid] = _encode_raw_segments_to_result(
                        raw_segs, params, ev, timings, infer_v2_sha256=sha
                    )
            else:
                evs: List[Dict[str, Any]] = []
                raw_batch = engine.synthesize_raw_segments_batch(
                    params_batch,
                    max_batch_size=int(batch_size),
                    evidences_out=evs,
                )
                for idx, ((sid, params), (raw_segs, timings)) in enumerate(zip(batch, raw_batch)):
                    ev = evs[idx] if idx < len(evs) else {}
                    results_by_id[sid] = _encode_raw_segments_to_result(
                        raw_segs, params, ev, timings, infer_v2_sha256=sha
                    )

        if is_padded_out is not None:
            is_padded_out.update(
                _compute_batch_padding_flags(
                    engine=engine,
                    batch=batch,
                    results_by_id=results_by_id,
                    capture_codes_by_id=capture_codes_by_id,
                )
            )

        for sid, lat_list in batch_latents.items():
            all_latents[sid] = lat_list
        for sid, mel_list in batch_mels.items():
            all_mels[sid] = mel_list

    return results_by_id, all_latents, all_mels


# ---------------------------------------------------------------------------
# Checkpoint 4: Chinese ASR Readback & Crosstalk Gate
# ---------------------------------------------------------------------------

_KEEP_ZH_ALNUM_RE = re.compile(r"[^\u4e00-\u9fff0-9a-z]")


def normalize_zh_text(text: str) -> str:
    """Normalize Chinese/mixed text for CER & char-similarity comparison.

    Applies NFKC normalization, lowercases ASCII, and keeps only CJK unified
    ideographs and ASCII alphanumeric characters (stripping punctuation & whitespace).
    """
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text)).lower()
    return _KEEP_ZH_ALNUM_RE.sub("", norm)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def compute_cer(ref: str, hyp: str) -> float:
    """Compute normalized Chinese Character Error Rate (CER)."""
    nr = normalize_zh_text(ref)
    nh = normalize_zh_text(hyp)
    if not nr:
        return 0.0 if not nh else 1.0
    return float(levenshtein_distance(nr, nh)) / float(len(nr))


def compute_char_similarity(a: str, b: str) -> float:
    """Compute normalized edit-distance similarity in [0.0, 1.0]."""
    na = normalize_zh_text(a)
    nb = normalize_zh_text(b)
    max_len = max(len(na), len(nb))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(na, nb)
    return max(0.0, 1.0 - float(dist) / float(max_len))


def compute_char_overlap(a: str, b: str) -> float:
    """Compute multiset character F1 overlap in [0.0, 1.0]."""
    na = normalize_zh_text(a)
    nb = normalize_zh_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    ca = Counter(na)
    cb = Counter(nb)
    inter = sum((ca & cb).values())
    return float(2 * inter) / float(len(na) + len(nb))


def is_nonverbal_or_scream(target_text: str, b1_transcript: str) -> bool:
    """Return True if the B=1 utterance itself is non-verbal / scream / very short interjection."""
    nt = normalize_zh_text(target_text)
    nb1 = normalize_zh_text(b1_transcript)
    if len(nb1) == 0:
        return True
    if len(nt) <= 2 and len(nb1) <= 2:
        return True
    if len(nb1) <= 3 and compute_char_similarity(nt, nb1) < 0.20:
        return True
    return False


def evaluate_asr_readback_gate(
    samples: Sequence[Dict[str, Any]],
    b1_transcripts: Dict[str, str],
    bn_transcripts: Dict[str, str],
    min_mean_sim: float = 0.90,
    min_sample_sim: float = 0.65,
    crosstalk_sim_threshold: float = 0.60,
    crosstalk_margin: float = 0.15,
    sampling_gate: bool = False,
    max_median_cer_delta: float = 0.05,
) -> Dict[str, Any]:
    """Checkpoint 4: ASR readback & zero-crosstalk gate.

    - Deterministic mode (``sampling_gate=False``):
        0 crosstalk AND mean B=N vs B=1 char_sim >= 0.90 AND non-exempt min_sim >= 0.65.
    - Sampling mode (``sampling_gate=True``):
        0 crosstalk AND median capped CER (``min(cer, 1.0)``) of B=N <= B=1 + 0.05.
    """
    per_sample: List[Dict[str, Any]] = []
    failures: List[str] = []
    crosstalk_events: List[Dict[str, Any]] = []
    non_exempt_sims: List[float] = []
    all_sims: List[float] = []
    b1_cers: List[float] = []
    bn_cers: List[float] = []
    b1_capped_cers: List[float] = []
    bn_capped_cers: List[float] = []

    target_by_id = {str(r["sample_id"]): str(r.get("text", "")) for r in samples}
    sample_ids = [str(r["sample_id"]) for r in samples]

    for sid in sample_ids:
        target = target_by_id[sid]
        t_b1 = b1_transcripts.get(sid)
        t_bn = bn_transcripts.get(sid)
        if t_b1 is None or t_bn is None:
            failures.append(
                f"CP4 {sid}: missing ASR transcript (b1={t_b1 is not None}, bn={t_bn is not None})"
            )
            continue

        cer_b1 = compute_cer(target, t_b1)
        cer_bn = compute_cer(target, t_bn)
        capped_cer_b1 = min(cer_b1, 1.0)
        capped_cer_bn = min(cer_bn, 1.0)
        overlap_b1 = compute_char_overlap(target, t_b1)
        overlap_bn = compute_char_overlap(target, t_bn)
        bn_vs_b1_sim = compute_char_similarity(t_b1, t_bn)
        bn_vs_b1_overlap = compute_char_overlap(t_b1, t_bn)
        bn_vs_target_sim = compute_char_similarity(target, t_bn)
        exempt = is_nonverbal_or_scream(target, t_b1)

        b1_cers.append(cer_b1)
        bn_cers.append(cer_bn)
        b1_capped_cers.append(capped_cer_b1)
        bn_capped_cers.append(capped_cer_bn)
        all_sims.append(bn_vs_b1_sim)
        if not exempt:
            non_exempt_sims.append(bn_vs_b1_sim)
            if not sampling_gate and bn_vs_b1_sim < float(min_sample_sim):
                failures.append(
                    f"CP4 {sid}: B=N vs B=1 char_sim={bn_vs_b1_sim:.4f} < {min_sample_sim:.4f} "
                    f"(b1={t_b1!r}, bn={t_bn!r})"
                )

        # Crosstalk check: does B=N match another sample's text/B=1 much better than its own?
        norm_bn = normalize_zh_text(t_bn)
        best_other_sid: Optional[str] = None
        best_other_sim = 0.0
        if len(norm_bn) >= 4:
            self_best = max(bn_vs_b1_sim, bn_vs_target_sim)
            for other_sid in sample_ids:
                if other_sid == sid:
                    continue
                other_target = target_by_id[other_sid]
                if compute_char_similarity(target, other_target) >= 0.50:
                    continue
                other_b1 = b1_transcripts.get(other_sid, "")
                sim_other = max(
                    compute_char_similarity(other_target, t_bn),
                    compute_char_similarity(other_b1, t_bn) if other_b1 else 0.0,
                )
                if sim_other > best_other_sim:
                    best_other_sim = sim_other
                    best_other_sid = other_sid

            if (
                best_other_sid is not None
                and best_other_sim >= float(crosstalk_sim_threshold)
                and best_other_sim > self_best + float(crosstalk_margin)
            ):
                event = {
                    "sample_id": sid,
                    "matched_other_id": best_other_sid,
                    "other_sim": round(best_other_sim, 4),
                    "self_sim": round(self_best, 4),
                    "bn_transcript": t_bn,
                    "other_target": target_by_id[best_other_sid],
                }
                crosstalk_events.append(event)
                failures.append(
                    f"CP4 CROSSTALK on {sid}: B=N transcript matches {best_other_sid} "
                    f"(other_sim={best_other_sim:.4f} vs self_sim={self_best:.4f})"
                )

        per_sample.append(
            {
                "sample_id": sid,
                "target_text": target,
                "b1_transcript": t_b1,
                "bn_transcript": t_bn,
                "b1_cer": round(cer_b1, 4),
                "bn_cer": round(cer_bn, 4),
                "b1_char_overlap": round(overlap_b1, 4),
                "bn_char_overlap": round(overlap_bn, 4),
                "bn_vs_b1_char_sim": round(bn_vs_b1_sim, 4),
                "bn_vs_b1_char_overlap": round(bn_vs_b1_overlap, 4),
                "nonverbal_exempt": bool(exempt),
                "best_other_id": best_other_sid,
                "best_other_sim": round(best_other_sim, 4),
            }
        )

    sim_pool = non_exempt_sims if non_exempt_sims else all_sims
    mean_sim = float(np.mean(sim_pool)) if sim_pool else 0.0
    min_sim = float(np.min(sim_pool)) if sim_pool else 0.0
    median_b1_capped_cer = float(np.median(b1_capped_cers)) if b1_capped_cers else 0.0
    median_bn_capped_cer = float(np.median(bn_capped_cers)) if bn_capped_cers else 0.0

    if not sim_pool:
        failures.append("CP4: no transcripts evaluated")
    elif sampling_gate:
        if median_bn_capped_cer > median_b1_capped_cer + float(max_median_cer_delta) + 1e-12:
            failures.append(
                f"CP4 (sampling): median capped CER B=N ({median_bn_capped_cer:.4f}) > "
                f"B=1 ({median_b1_capped_cer:.4f}) + {max_median_cer_delta:.4f}"
            )
    elif mean_sim < float(min_mean_sim):
        failures.append(
            f"CP4: mean B=N vs B=1 char_sim={mean_sim:.4f} < {min_mean_sim:.4f}"
        )

    return {
        "name": "checkpoint4_asr_readback",
        "mode": "sampling" if sampling_gate else "deterministic",
        "passed": len(failures) == 0,
        "thresholds": {
            "sampling_gate": bool(sampling_gate),
            "min_mean_sim": float(min_mean_sim),
            "min_sample_sim": float(min_sample_sim),
            "max_median_cer_delta": float(max_median_cer_delta),
            "crosstalk_sim_threshold": float(crosstalk_sim_threshold),
            "crosstalk_margin": float(crosstalk_margin),
        },
        "num_samples": len(sample_ids),
        "evaluated_samples": len(all_sims),
        "non_exempt_samples": len(non_exempt_sims),
        "mean_bn_vs_b1_char_sim": round(mean_sim, 6),
        "min_bn_vs_b1_char_sim": round(min_sim, 6),
        "mean_b1_cer": round(float(np.mean(b1_cers)) if b1_cers else 0.0, 6),
        "mean_bn_cer": round(float(np.mean(bn_cers)) if bn_cers else 0.0, 6),
        "median_b1_capped_cer": round(median_b1_capped_cer, 6),
        "median_bn_capped_cer": round(median_bn_capped_cer, 6),
        "crosstalk_count": len(crosstalk_events),
        "crosstalk_events": crosstalk_events,
        "failures": failures,
        "per_sample": per_sample,
    }


def _load_wav_16k_float32(wav_path: Path) -> np.ndarray:
    """Read a mono/stereo PCM16 WAV file and resample to 16kHz float32."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    if sr == 16000 or pcm.size == 0:
        return pcm
    try:
        import torch  # type: ignore
        import torchaudio  # type: ignore

        t = torch.from_numpy(pcm).unsqueeze(0)
        resampled = torchaudio.functional.resample(t, orig_freq=sr, new_freq=16000)
        return resampled.squeeze(0).numpy()
    except Exception:
        new_len = max(1, int(round(pcm.shape[0] * 16000.0 / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=pcm.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, pcm).astype(np.float32)


def transcribe_wavs_with_whisper(
    wav_paths_by_id: Dict[str, Path],
    asr_model_path: str,
    device: str = "cuda:0",
) -> Dict[str, str]:
    """Transcribe a dict of ``{sample_id: wav_path}`` using local HF Whisper (language='zh')."""
    import torch  # type: ignore
    from transformers import AutoProcessor, WhisperForConditionalGeneration  # type: ignore

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    run_device = str(device) if use_cuda else "cpu"
    torch_dtype = torch.float16 if use_cuda else torch.float32

    processor = AutoProcessor.from_pretrained(asr_model_path)
    model = WhisperForConditionalGeneration.from_pretrained(
        asr_model_path,
        torch_dtype=torch_dtype,
    ).to(run_device)
    model.eval()

    transcripts: Dict[str, str] = {}
    try:
        with torch.no_grad():
            for sid, wav_path in wav_paths_by_id.items():
                audio_16k = _load_wav_16k_float32(wav_path)
                inputs = processor(
                    audio_16k,
                    sampling_rate=16000,
                    return_tensors="pt",
                )
                input_features = inputs["input_features"].to(device=run_device, dtype=torch_dtype)
                gen_kwargs: Dict[str, Any] = {"language": "zh", "task": "transcribe"}
                try:
                    predicted_ids = model.generate(input_features, **gen_kwargs)
                except TypeError:
                    forced_ids = processor.get_decoder_prompt_ids(language="zh", task="transcribe")
                    predicted_ids = model.generate(
                        input_features,
                        forced_decoder_ids=forced_ids,
                    )
                text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
                transcripts[sid] = str(text).strip()
    finally:
        del model
        del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return transcripts


# ---------------------------------------------------------------------------
# Optional upstream IndexTTS2 comparison (--include-upstream)
# ---------------------------------------------------------------------------


def run_upstream_comparison(
    engine: SuccessTTSEngine,
    sample_pairs: Sequence[Tuple[str, SynthesisParams]],
    b1_results: Optional[Dict[str, SynthesisResult]] = None,
    limit: int = 4,
) -> Dict[str, Any]:
    """Compare successTTS B=1 greedy output against upstream IndexTTS2.infer on first ``limit`` samples.

    Bypasses ``engine.frontend_adapter`` on the successTTS B=1 comparison calls so both
    successTTS and upstream ``IndexTTS2.infer`` receive identical raw text with
    ``do_sample=False, num_beams=1``.
    """
    import torch  # type: ignore

    subset = list(sample_pairs[: max(1, int(limit))])
    per_sample: List[Dict[str, Any]] = []
    dur_diffs: List[float] = []
    wav_rmses: List[float] = []

    had_frontend = getattr(engine, "frontend_adapter", None) is not None
    orig_adapter = getattr(engine, "frontend_adapter", None)

    with tempfile.TemporaryDirectory(prefix="successtts_upstream_") as tmpdir:
        try:
            if had_frontend:
                engine.frontend_adapter = None

            for sid, params in subset:
                raw_params = SynthesisParams(
                    text=params.text,
                    spk_audio_prompt=params.spk_audio_prompt,
                    emo_audio_prompt=params.emo_audio_prompt,
                    emo_alpha=params.emo_alpha,
                    cfg_rate=params.cfg_rate,
                    repetition_penalty=params.repetition_penalty,
                    num_beams=1,
                    diffusion_steps=params.diffusion_steps,
                    seed=params.seed,
                    do_sample=False,
                    top_p=params.top_p,
                    top_k=params.top_k,
                    temperature=params.temperature,
                    length_penalty=params.length_penalty,
                    max_mel_tokens=params.max_mel_tokens,
                    max_text_tokens_per_segment=params.max_text_tokens_per_segment,
                    interval_silence_ms=params.interval_silence_ms,
                )

                # Re-run successTTS B=1 with raw text (bypassing frontend_adapter) to remove confound
                if had_frontend or b1_results is None or sid not in b1_results:
                    b1_res = engine.synthesize(raw_params)
                else:
                    b1_res = b1_results[sid]

                out_wav = Path(tmpdir) / f"{sid}_upstream.wav"
                if params.seed is not None:
                    torch.manual_seed(int(params.seed))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(params.seed))
                infer_kwargs: Dict[str, Any] = {
                    "spk_audio_prompt": params.spk_audio_prompt,
                    "text": params.text,
                    "output_path": str(out_wav),
                    "do_sample": False,
                    "num_beams": 1,
                    "top_p": params.top_p,
                    "top_k": params.top_k,
                    "temperature": params.temperature,
                    "length_penalty": params.length_penalty,
                    "max_mel_tokens": params.max_mel_tokens,
                    "max_text_tokens_per_segment": params.max_text_tokens_per_segment,
                }
                if params.emo_audio_prompt is not None:
                    infer_kwargs["emo_audio_prompt"] = params.emo_audio_prompt
                if params.emo_alpha is not None:
                    infer_kwargs["emo_alpha"] = params.emo_alpha

                engine.model.infer(**infer_kwargs)
                up_bytes = out_wav.read_bytes()
                w_up, sr_up = decode_wav_float32(up_bytes)
                up_dur = w_up.shape[0] / float(max(1, sr_up))

                w_b1, _ = decode_wav_float32(b1_res.wav_bytes)
                dur_diff = abs(float(b1_res.duration) - float(up_dur))
                n = min(w_b1.shape[0], w_up.shape[0])
                rmse = float(np.sqrt(np.mean((w_b1[:n] - w_up[:n]) ** 2))) if n > 0 else float("inf")
                dur_diffs.append(dur_diff)
                wav_rmses.append(rmse)
                per_sample.append(
                    {
                        "sample_id": sid,
                        "b1_duration_s": round(float(b1_res.duration), 4),
                        "upstream_duration_s": round(float(up_dur), 4),
                        "dur_diff_s": round(dur_diff, 4),
                        "wav_rmse": round(rmse, 6) if np.isfinite(rmse) else None,
                    }
                )
        finally:
            if had_frontend:
                engine.frontend_adapter = orig_adapter

    return {
        "num_samples": len(per_sample),
        "frontend_v2_bypassed": bool(had_frontend),
        "max_dur_diff_s": round(float(max(dur_diffs)) if dur_diffs else 0.0, 4),
        "mean_dur_diff_s": round(float(np.mean(dur_diffs)) if dur_diffs else 0.0, 4),
        "mean_wav_rmse": round(float(np.mean(wav_rmses)) if wav_rmses else 0.0, 6),
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P0 3-Checkpoint Tensor Parity & ASR Readback Gate for successTTS."
    )
    parser.add_argument(
        "--eval-set",
        default=DEFAULT_EVAL_SET,
        help=f"Path to eval JSONL (default: {DEFAULT_EVAL_SET}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=16,
        help="Maximum number of eval samples to verify (default: 16).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Micro-batch size N to compare against B=1 (default: 4).",
    )
    parser.add_argument(
        "--max-len-ratio",
        type=float,
        default=1.5,
        help="Maximum length ratio within a length bucket (default: 1.5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed per-sample seed (default: 42).",
    )
    parser.add_argument(
        "--profile",
        default="pc_16g",
        help="Hardware profile name (default: pc_16g).",
    )
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="IndexTTS2 checkpoints directory (default: env SUCCESSTTS_MODEL_DIR).",
    )
    parser.add_argument(
        "--indextts-repo-dir",
        "--indextts-repo",
        dest="indextts_repo_dir",
        default=None,
        help="Optional upstream index-tts repository directory.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device for TTS and Whisper ASR (default: cuda:0).",
    )
    parser.add_argument(
        "--frontend-v2",
        action="store_true",
        help="Enable v2 pronunciation/glossary frontend.",
    )
    parser.add_argument(
        "--glossary-path",
        default="hybrid",
        help="Glossary YAML path or built-in preset (default: hybrid).",
    )
    parser.add_argument(
        "--include-upstream",
        action="store_true",
        help="Also compare successTTS B=1 against upstream IndexTTS2 greedy output on first 4 samples.",
    )
    parser.add_argument(
        "--asr-model",
        default=None,
        help="Optional local HF Whisper model directory for Checkpoint 4 ASR readback gate.",
    )
    parser.add_argument(
        "--wavs-dir",
        default=None,
        help="Existing WAV directory containing b1/ and b{N}/ subdirs (used with --asr-only).",
    )
    parser.add_argument(
        "--asr-only",
        action="store_true",
        help="Skip TTS synthesis and run Checkpoint 4 ASR readback directly on --wavs-dir.",
    )
    parser.add_argument(
        "--sampling-gate",
        action="store_true",
        default=False,
        help="Use sampling-mode CP4 gate (0 crosstalk & median capped CER B=N <= B=1 + 0.05) instead of deterministic char_sim gate.",
    )
    parser.add_argument(
        "--save-wavs-dir",
        default=None,
        help="Optional directory to save synthesized B=1 (b1/) and B=N (b{N}/) WAVs.",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write structured JSON report.",
    )
    parser.add_argument(
        "--fail-on-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit with code 1 if any gate fails (default: True).",
    )
    return parser


def _resolve_eval_path(eval_set_arg: str) -> Path:
    eval_path = Path(eval_set_arg)
    if eval_path.is_file():
        return eval_path
    fallback = REPO_ROOT.parent / "indextts_lab" / "eval" / "eval_set_48.jsonl"
    if eval_set_arg == DEFAULT_EVAL_SET and fallback.is_file():
        return fallback
    raise SystemExit(f"Eval set not found: {eval_path}")


def _dump_wavs(out_dir: Path, results_by_id: Dict[str, SynthesisResult]) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for sid, res in results_by_id.items():
        p = out_dir / f"{sid}.wav"
        p.write_bytes(res.wav_bytes)
        paths[sid] = p
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    eval_path = _resolve_eval_path(args.eval_set)
    raw_rows = load_eval_samples(eval_path, limit=args.limit)
    samples = normalize_eval_rows(raw_rows)
    if not samples:
        raise SystemExit(f"Eval set is empty: {eval_path}")

    bsz = int(args.batch_size)
    if bsz < 2:
        raise SystemExit(f"--batch-size must be >= 2 (got {bsz})")

    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "eval_set": str(eval_path),
        "num_samples": len(samples),
        "batch_size": bsz,
        "seed": int(args.seed),
        "profile": args.profile,
        "device": args.device,
        "frontend_v2": bool(args.frontend_v2),
        "glossary_path": args.glossary_path if args.frontend_v2 else None,
        "asr_only": bool(args.asr_only),
        "sampling_gate": bool(args.sampling_gate),
        "checkpoints": {},
    }

    b1_wav_paths: Dict[str, Path] = {}
    bn_wav_paths: Dict[str, Path] = {}
    temp_wav_dir: Optional[tempfile.TemporaryDirectory] = None
    all_failures: List[str] = []

    try:
        if args.asr_only:
            if not args.wavs_dir:
                raise SystemExit("--asr-only requires --wavs-dir")
            if not args.asr_model:
                raise SystemExit("--asr-only requires --asr-model")
            wavs_root = Path(args.wavs_dir)
            b1_dir = wavs_root / "b1"
            bn_dir = wavs_root / f"b{bsz}"
            if not b1_dir.is_dir() or not bn_dir.is_dir():
                raise SystemExit(f"Expected subdirectories {b1_dir} and {bn_dir}")
            for row in samples:
                sid = str(row["sample_id"])
                p1 = b1_dir / f"{sid}.wav"
                pn = bn_dir / f"{sid}.wav"
                if p1.is_file():
                    b1_wav_paths[sid] = p1
                if pn.is_file():
                    bn_wav_paths[sid] = pn
        else:
            indextts_repo = args.indextts_repo_dir or DEFAULT_INDEXTTS_REPO
            profile = get_profile(args.profile)
            engine = SuccessTTSEngine(
                profile=profile,
                model_dir=args.model_dir,
                indextts_repo_dir=indextts_repo,
                device=args.device,
                lazy_load=False,
                frontend_v2=args.frontend_v2,
                glossary_path=args.glossary_path if args.frontend_v2 else None,
            )

            greedy_pairs = build_greedy_params_list(samples, seed=args.seed, export_codes=True)
            # Warmup 1 sample
            engine.synthesize_batch([greedy_pairs[0][1]])

            # ---- Checkpoint 1: Greedy Discrete Codes (B=1 vs B=N) ----
            b1_cp1, _, _ = run_batch_with_capture(
                engine, greedy_pairs, batch_size=1, max_len_ratio=args.max_len_ratio
            )
            bn_cp1, _, _ = run_batch_with_capture(
                engine, greedy_pairs, batch_size=bsz, max_len_ratio=args.max_len_ratio
            )
            cp1 = evaluate_checkpoint1_codes(b1_cp1, bn_cp1)
            report["checkpoints"]["checkpoint1"] = cp1
            all_failures.extend(cp1["failures"])

            # Save WAVs if requested or needed for ASR
            if args.save_wavs_dir:
                save_root = Path(args.save_wavs_dir)
                b1_wav_paths = _dump_wavs(save_root / "b1", b1_cp1)
                bn_wav_paths = _dump_wavs(save_root / f"b{bsz}", bn_cp1)
            elif args.asr_model:
                temp_wav_dir = tempfile.TemporaryDirectory(prefix="successtts_parity_wavs_")
                tmp_root = Path(temp_wav_dir.name)
                b1_wav_paths = _dump_wavs(tmp_root / "b1", b1_cp1)
                bn_wav_paths = _dump_wavs(tmp_root / f"b{bsz}", bn_cp1)

            # ---- Checkpoint 2 & 3: Injected B=1 Codes -> Latent, CFM Mel, Waveform ----
            b1_codes_by_id: Dict[str, List[List[int]]] = {}
            for sid, res in b1_cp1.items():
                exported = (res.save_evidence or {}).get("exported_codes")
                if exported:
                    b1_codes_by_id[sid] = exported

            injected_pairs = build_greedy_params_list(
                samples,
                seed=args.seed,
                export_codes=True,
                injected_codes_by_id=b1_codes_by_id,
            )
            b1_inj, b1_latents, b1_mels = run_batch_with_capture(
                engine,
                injected_pairs,
                batch_size=1,
                max_len_ratio=args.max_len_ratio,
                capture_codes_by_id=b1_codes_by_id,
            )
            bn_is_padded: Dict[str, bool] = {}
            bn_inj, bn_latents, bn_mels = run_batch_with_capture(
                engine,
                injected_pairs,
                batch_size=bsz,
                max_len_ratio=args.max_len_ratio,
                capture_codes_by_id=b1_codes_by_id,
                is_padded_out=bn_is_padded,
            )

            cp2 = evaluate_checkpoint2_latent(
                b1_latents, bn_latents, is_padded_by_id=bn_is_padded
            )
            cp3 = evaluate_checkpoint3_cfm_and_wav(b1_mels, bn_mels, b1_inj, bn_inj)
            report["checkpoints"]["checkpoint2"] = cp2
            report["checkpoints"]["checkpoint3"] = cp3
            all_failures.extend(cp2["failures"])
            all_failures.extend(cp3["failures"])

            # Optional upstream IndexTTS2 comparison on first 4 samples
            if args.include_upstream:
                report["upstream_comparison"] = run_upstream_comparison(
                    engine=engine,
                    sample_pairs=greedy_pairs,
                    b1_results=b1_cp1,
                    limit=4,
                )

            # Unload TTS model from GPU before loading Whisper ASR
            if args.asr_model:
                import torch  # type: ignore

                del engine
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # ---- Checkpoint 4: ASR Readback Gate ----
        if args.asr_model:
            b1_transcripts = transcribe_wavs_with_whisper(
                b1_wav_paths, asr_model_path=args.asr_model, device=args.device
            )
            bn_transcripts = transcribe_wavs_with_whisper(
                bn_wav_paths, asr_model_path=args.asr_model, device=args.device
            )
            cp4 = evaluate_asr_readback_gate(
                samples,
                b1_transcripts,
                bn_transcripts,
                sampling_gate=bool(args.sampling_gate),
            )
            report["checkpoints"]["checkpoint4"] = cp4
            all_failures.extend(cp4["failures"])

    finally:
        if temp_wav_dir is not None:
            temp_wav_dir.cleanup()

    report["elapsed_s"] = round(time.perf_counter() - t_start, 3)
    report["gate_passed"] = len(all_failures) == 0
    report["gate_failures"] = all_failures

    # Print concise summary table
    print("=== P0 Parity & ASR Readback Gate Summary ===")
    for key, cp in report["checkpoints"].items():
        status = "PASS" if cp.get("passed") else "FAIL"
        if key == "checkpoint1":
            print(
                f"  [CP1 Greedy Codes]   {status} | exact_match={cp['exact_match_rate'] * 100:.2f}% "
                f"| max_dur_diff={cp['max_dur_diff_s']:.4f}s | earliest_diverge={cp['earliest_diverge_step']}"
            )
        elif key == "checkpoint2":
            print(
                f"  [CP2 GPT Latent]     {status} | min_cos_sim={cp['min_cosine_sim']:.6f} "
                f"| max_rel_l2={cp['max_rel_l2']} | max_abs_diff={cp['max_abs_diff']} "
                f"| warns={len(cp.get('warnings') or [])}"
            )
        elif key == "checkpoint3":
            print(
                f"  [CP3 CFM Mel & WAV]  {status} | max_wav_rmse={cp['max_wav_rmse']} "
                f"| max_dur_diff={cp['max_dur_diff_s']:.6f}s | min_mel_cos={cp['min_mel_cosine_sim']:.6f} "
                f"| max_mel_rmse={cp.get('max_mel_rmse')} | warns={len(cp.get('warnings') or [])}"
            )
        elif key == "checkpoint4":
            print(
                f"  [CP4 ASR Readback]   {status} ({cp.get('mode', 'deterministic')}) "
                f"| mean_sim={cp['mean_bn_vs_b1_char_sim']:.4f} "
                f"| min_sim={cp['min_bn_vs_b1_char_sim']:.4f} | crosstalk={cp['crosstalk_count']} "
                f"| med_cap_cer_b1={cp.get('median_b1_capped_cer', 0.0):.4f} "
                f"| med_cap_cer_bn={cp.get('median_bn_capped_cer', 0.0):.4f}"
            )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.fail_on_gate and not report["gate_passed"]:
        print("\n[GATE FAILED] Parity gate violations:", file=sys.stderr)
        for reason in all_failures:
            print(f"  - {reason}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
