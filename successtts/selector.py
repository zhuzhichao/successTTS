"""P2-2 Best-of-N Candidate Selector & Calibrated DSP Artifact Scorer for successTTS.

Implements the P2-2 Plan Gate architecture:
  1. Hard rejection first: rejects candidates with ``hit_max_mel_tokens``, empty/silent
     audio, NaN/Inf waveforms, or extreme duration ratio vs reference.
  2. Loose Whisper CER veto ONLY (never a ranking score): when optional ASR CER is
     supplied, vetoes obvious gibberish / dropped-sentence collapse (``cer > 0.85``
     with ``text_len >= 6``), never ranking surviving candidates by CER.
  3. Calibrated pure-CPU DSP scoring: ranks surviving candidates by spectral flatness
     spikes, pre-clamp peak excess, clipping ratio, high-frequency 6-11 kHz energy
     excess, and mild duration closeness to reference.
  4. Explicit all-fail handling: if all N candidates fail hard gates, returns
     ``all_failed=True`` and ``selected_index=None`` (with ``best_fallback_index``
     exposed strictly for audit).
  5. Reproducible winning-candidate code export: records ``exported_codes``,
     ``codes_sha256``, ``candidate_index``, ``batch_seed``, ``temperature``, and
     ``repetition_penalty`` so any selected utterance can be re-synthesized later.
"""

from __future__ import annotations

import io
import math
import time
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .engine import (
    DEFAULT_SAMPLING_RATE,
    SynthesisParams,
    SynthesisResult,
    _combine_code_sha256,
    _compute_code_sha256,
)
from .pipeline import DubbingJob

_EPS = 1e-12


def decode_wav_bytes_float32(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode mono/multi-channel PCM16 WAV bytes into a 1D float32 numpy array in [-1, 1]."""
    if not wav_bytes:
        return np.zeros(0, dtype=np.float32), DEFAULT_SAMPLING_RATE
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = int(wf.getframerate())
        n_channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32), sr
    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483647.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float32), sr


def compute_codes_sha256(
    exported_codes: Optional[Sequence[Union[int, Sequence[int]]]],
) -> str:
    """Compute a deterministic SHA-256 digest for exported discrete speech codes.

    Matches ``engine._compute_code_sha256`` / ``engine._combine_code_sha256`` so the
    digest is identical to ``save_evidence["code_sha256"]``.
    """
    if not exported_codes:
        return ""
    first = exported_codes[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        seg_hashes = [_compute_code_sha256(seg) for seg in exported_codes]  # type: ignore[arg-type]
        return _combine_code_sha256(seg_hashes)
    return _compute_code_sha256(exported_codes)  # type: ignore[arg-type]


@dataclass
class SelectorConfig:
    """Explicit, calibratable thresholds and weights for P2-2 Best-of-N selection."""

    # --- Hard rejection gates ---
    reject_hit_max_mel_tokens: bool = True
    min_duration_s: float = 0.05
    min_peak_float: float = 1e-5
    min_dur_ratio: float = 0.35
    max_dur_ratio: float = 3.5

    # --- Loose ASR CER veto ONLY (NEVER used for ranking) ---
    enable_asr_cer_veto: bool = True
    max_asr_cer_veto: float = 0.85
    min_text_len_for_cer_veto: int = 6

    # --- DSP analysis parameters (aligned with P2-1 dsp_metrics) ---
    flatness_sfm_threshold: float = 0.35
    flatness_active_db: float = -40.0
    clip_sample_threshold: float = 0.99

    # --- Calibrated DSP penalty thresholds & weights (lower penalty = better) ---
    preclamp_peak_warn: float = 0.95
    hf_ratio_warn: float = 0.12
    dur_ratio_target: float = 1.0

    weight_flatness_spikes: float = 3.0
    weight_preclamp_excess: float = 4.0
    weight_clipping_ratio: float = 10.0
    weight_hf_excess: float = 8.0
    weight_dur_deviation: float = 1.0


@dataclass
class CandidateMetrics:
    """Pure-CPU DSP metrics, hard-gate outcome, and calibrated penalty for one candidate."""

    candidate_index: int = 0
    duration_s: float = 0.0
    ref_dur_s: Optional[float] = None
    dur_ratio: Optional[float] = None
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    peak_float: float = 0.0
    preclamp_peak: Optional[float] = None
    clipping_ratio: float = 0.0
    hf_6_11k_ratio: float = 0.0
    flatness_spikes: int = 0
    hit_max_mel_tokens: bool = False
    has_nan_or_inf: bool = False
    is_empty: bool = False
    asr_cer: Optional[float] = None
    text_len: Optional[int] = None
    hard_failed: bool = False
    fail_reasons: List[str] = field(default_factory=list)
    dsp_penalty: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_index": int(self.candidate_index),
            "duration_s": round(float(self.duration_s), 4),
            "ref_dur_s": round(float(self.ref_dur_s), 4) if self.ref_dur_s is not None else None,
            "dur_ratio": round(float(self.dur_ratio), 4) if self.dur_ratio is not None else None,
            "rms_dbfs": round(float(self.rms_dbfs), 2),
            "peak_dbfs": round(float(self.peak_dbfs), 2),
            "peak_float": round(float(self.peak_float), 6),
            "preclamp_peak": round(float(self.preclamp_peak), 6) if self.preclamp_peak is not None else None,
            "clipping_ratio": round(float(self.clipping_ratio), 6),
            "hf_6_11k_ratio": round(float(self.hf_6_11k_ratio), 6),
            "flatness_spikes": int(self.flatness_spikes),
            "hit_max_mel_tokens": bool(self.hit_max_mel_tokens),
            "has_nan_or_inf": bool(self.has_nan_or_inf),
            "is_empty": bool(self.is_empty),
            "asr_cer": round(float(self.asr_cer), 4) if self.asr_cer is not None else None,
            "text_len": int(self.text_len) if self.text_len is not None else None,
            "hard_failed": bool(self.hard_failed),
            "fail_reasons": list(self.fail_reasons),
            "dsp_penalty": (
                round(float(self.dsp_penalty), 6)
                if math.isfinite(self.dsp_penalty)
                else "inf"
            ),
            "score_breakdown": {
                k: round(float(v), 6) for k, v in self.score_breakdown.items()
            },
        }


@dataclass
class SelectionResult:
    """Outcome of Best-of-N candidate selection with full audit & reproducibility metadata."""

    selected_index: Optional[int]
    all_failed: bool
    status: str  # "ok" or "all_failed"
    candidates: List[CandidateMetrics]
    winning_metrics: Optional[CandidateMetrics] = None
    best_fallback_index: Optional[int] = None

    # Populated when run via BestOfNRunner / synthesize_best_of_n:
    wav_bytes: Optional[bytes] = None
    sampling_rate: int = DEFAULT_SAMPLING_RATE
    duration: float = 0.0
    exported_codes: Optional[List[List[int]]] = None
    codes_sha256: str = ""
    candidate_index: Optional[int] = None
    batch_seed: Optional[int] = None
    seed: Optional[int] = None
    temperature: Optional[float] = None
    repetition_penalty: Optional[float] = None
    save_evidence: Dict[str, Any] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)
    candidate_audit: List[Dict[str, Any]] = field(default_factory=list)

    def to_audit_dict(self) -> Dict[str, Any]:
        """Serialize selection outcome and audit metadata to JSON-friendly dict (no raw WAV bytes)."""
        return {
            "status": self.status,
            "all_failed": bool(self.all_failed),
            "selected_index": self.selected_index,
            "candidate_index": self.candidate_index,
            "best_fallback_index": self.best_fallback_index,
            "sampling_rate": int(self.sampling_rate),
            "duration": round(float(self.duration), 4),
            "codes_sha256": self.codes_sha256,
            "has_exported_codes": self.exported_codes is not None,
            "batch_seed": self.batch_seed,
            "seed": self.seed,
            "temperature": self.temperature,
            "repetition_penalty": self.repetition_penalty,
            "winning_metrics": self.winning_metrics.to_dict() if self.winning_metrics is not None else None,
            "candidates": [c.to_dict() for c in self.candidates],
            "candidate_audit": list(self.candidate_audit),
            "timings": {k: round(float(v), 6) for k, v in self.timings.items()},
        }


def evaluate_hard_gates(
    metrics: CandidateMetrics,
    config: SelectorConfig,
) -> Tuple[bool, List[str]]:
    """Evaluate all hard rejection gates and the loose optional ASR CER veto."""
    reasons: List[str] = []

    if metrics.is_empty:
        reasons.append("empty_audio")
    if metrics.has_nan_or_inf:
        reasons.append("nan_or_inf")
    if config.reject_hit_max_mel_tokens and metrics.hit_max_mel_tokens:
        reasons.append("hit_max_mel_tokens")

    if not metrics.is_empty and not metrics.has_nan_or_inf:
        if metrics.duration_s < float(config.min_duration_s):
            reasons.append(f"duration_too_short:{metrics.duration_s:.4f}<{config.min_duration_s:.4f}")
        if metrics.peak_float < float(config.min_peak_float):
            reasons.append(f"silent_audio:peak={metrics.peak_float:.2e}<{config.min_peak_float:.2e}")

    if metrics.ref_dur_s is not None and metrics.ref_dur_s > 0.0 and metrics.dur_ratio is not None:
        if metrics.dur_ratio < float(config.min_dur_ratio):
            reasons.append(f"dur_ratio_too_low:{metrics.dur_ratio:.3f}<{config.min_dur_ratio:.3f}")
        elif metrics.dur_ratio > float(config.max_dur_ratio):
            reasons.append(f"dur_ratio_too_high:{metrics.dur_ratio:.3f}>{config.max_dur_ratio:.3f}")

    # Loose Whisper CER veto ONLY (never used for ranking)
    if (
        config.enable_asr_cer_veto
        and metrics.asr_cer is not None
        and metrics.text_len is not None
        and int(metrics.text_len) >= int(config.min_text_len_for_cer_veto)
        and float(metrics.asr_cer) > float(config.max_asr_cer_veto)
    ):
        reasons.append(f"asr_cer_veto:{metrics.asr_cer:.3f}>{config.max_asr_cer_veto:.3f}")

    return (len(reasons) > 0), reasons


def score_candidate_dsp(
    metrics: CandidateMetrics,
    config: SelectorConfig,
) -> Tuple[float, Dict[str, float]]:
    """Compute calibrated DSP artifact penalty (lower is better).

    NOTE: ``asr_cer`` is deliberately NEVER included in this ranking score.
    """
    if metrics.is_empty or metrics.has_nan_or_inf:
        return float("inf"), {
            "flatness_spikes": float("inf"),
            "preclamp_excess": float("inf"),
            "clipping_ratio": float("inf"),
            "hf_excess": float("inf"),
            "dur_deviation": float("inf"),
        }

    # 1. Spectral flatness spikes (metallic screech / harsh noise bursts)
    flatness_pen = float(config.weight_flatness_spikes) * float(max(0, metrics.flatness_spikes))

    # 2. Pre-clamp peak excess above safe headroom
    effective_peak = (
        float(metrics.preclamp_peak)
        if metrics.preclamp_peak is not None
        else float(metrics.peak_float)
    )
    preclamp_excess = max(0.0, effective_peak - float(config.preclamp_peak_warn))
    preclamp_pen = float(config.weight_preclamp_excess) * preclamp_excess

    # 3. Sample-level clipping ratio
    clip_pen = float(config.weight_clipping_ratio) * float(max(0.0, metrics.clipping_ratio))

    # 4. High-frequency 6-11 kHz energy excess
    hf_excess = max(0.0, float(metrics.hf_6_11k_ratio) - float(config.hf_ratio_warn))
    hf_pen = float(config.weight_hf_excess) * hf_excess

    # 5. Mild duration closeness to reference (log-ratio distance)
    dur_pen = 0.0
    if (
        metrics.ref_dur_s is not None
        and metrics.ref_dur_s > 0.0
        and metrics.dur_ratio is not None
        and metrics.dur_ratio > 0.0
    ):
        target = max(float(config.dur_ratio_target), _EPS)
        dur_pen = float(config.weight_dur_deviation) * abs(math.log(metrics.dur_ratio / target))

    breakdown = {
        "flatness_spikes": flatness_pen,
        "preclamp_excess": preclamp_pen,
        "clipping_ratio": clip_pen,
        "hf_excess": hf_pen,
        "dur_deviation": dur_pen,
    }
    total = flatness_pen + preclamp_pen + clip_pen + hf_pen + dur_pen
    return float(total), breakdown


def compute_candidate_metrics(
    wav: Optional[np.ndarray],
    sr: int,
    ref_dur_s: Optional[float] = None,
    hit_max_mel_tokens: bool = False,
    preclamp_peak: Optional[float] = None,
    asr_cer: Optional[float] = None,
    *,
    text_len: Optional[int] = None,
    text: Optional[str] = None,
    candidate_index: int = 0,
    config: Optional[SelectorConfig] = None,
) -> CandidateMetrics:
    """Compute pure-CPU DSP metrics, hard-gate status, and calibrated penalty for a waveform."""
    cfg = config if config is not None else SelectorConfig()
    resolved_text_len = text_len if text_len is not None else (len(text.strip()) if text is not None else None)
    ref_dur_val = float(ref_dur_s) if (ref_dur_s is not None and float(ref_dur_s) > 0.0) else None
    preclamp_val = float(preclamp_peak) if preclamp_peak is not None else None
    cer_val = float(asr_cer) if asr_cer is not None else None

    if wav is None:
        m = CandidateMetrics(
            candidate_index=int(candidate_index),
            ref_dur_s=ref_dur_val,
            preclamp_peak=preclamp_val,
            hit_max_mel_tokens=bool(hit_max_mel_tokens),
            is_empty=True,
            asr_cer=cer_val,
            text_len=resolved_text_len,
        )
        m.hard_failed, m.fail_reasons = evaluate_hard_gates(m, cfg)
        m.dsp_penalty, m.score_breakdown = score_candidate_dsp(m, cfg)
        return m

    wav_1d = np.asarray(wav, dtype=np.float64).reshape(-1)
    n = int(wav_1d.shape[0])
    if n == 0 or int(sr) <= 0:
        m = CandidateMetrics(
            candidate_index=int(candidate_index),
            ref_dur_s=ref_dur_val,
            preclamp_peak=preclamp_val,
            hit_max_mel_tokens=bool(hit_max_mel_tokens),
            is_empty=True,
            asr_cer=cer_val,
            text_len=resolved_text_len,
        )
        m.hard_failed, m.fail_reasons = evaluate_hard_gates(m, cfg)
        m.dsp_penalty, m.score_breakdown = score_candidate_dsp(m, cfg)
        return m

    dur_s = float(n) / float(sr)
    dur_ratio = (dur_s / ref_dur_val) if ref_dur_val is not None else None

    if not bool(np.all(np.isfinite(wav_1d))):
        m = CandidateMetrics(
            candidate_index=int(candidate_index),
            duration_s=dur_s,
            ref_dur_s=ref_dur_val,
            dur_ratio=dur_ratio,
            preclamp_peak=preclamp_val,
            hit_max_mel_tokens=bool(hit_max_mel_tokens),
            has_nan_or_inf=True,
            is_empty=False,
            asr_cer=cer_val,
            text_len=resolved_text_len,
        )
        m.hard_failed, m.fail_reasons = evaluate_hard_gates(m, cfg)
        m.dsp_penalty, m.score_breakdown = score_candidate_dsp(m, cfg)
        return m

    abs_wav = np.abs(wav_1d)
    peak_float = float(np.max(abs_wav))
    rms = float(np.sqrt(np.mean(wav_1d * wav_1d)))
    peak_dbfs = 20.0 * math.log10(max(peak_float, _EPS))
    rms_dbfs = 20.0 * math.log10(max(rms, _EPS))
    clipping_ratio = float(np.mean(abs_wav >= float(cfg.clip_sample_threshold)))

    # Framed STFT: ~25ms Hann window, 10ms hop (pure NumPy, matches P2-1 dsp_metrics)
    nperseg = min(max(256, int(round(sr * 0.025))), n)
    nfft = 1 << (nperseg - 1).bit_length()
    hop = max(1, int(round(sr * 0.010)))
    n_frames = 1 + max(0, (n - nperseg) // hop)

    if n_frames > 0 and n >= nperseg:
        idx = np.arange(nperseg)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = wav_1d[idx]
        window = np.hanning(nperseg)
        win_norm = float(np.sum(window)) or 1.0
        spec = np.fft.rfft(frames * window[None, :], n=nfft, axis=1) / win_norm
        power = np.abs(spec) ** 2
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))

        total_mask = freqs >= 20.0
        nyq = float(sr) / 2.0
        hf_hi = min(11000.0, nyq)
        hf_mask = (freqs >= 6000.0) & (freqs <= hf_hi)

        total_energy = float(np.sum(power[:, total_mask])) if np.any(total_mask) else 0.0
        hf_energy = float(np.sum(power[:, hf_mask])) if np.any(hf_mask) else 0.0
        hf_ratio = hf_energy / max(total_energy, _EPS)

        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        frame_rms_db = 20.0 * np.log10(np.maximum(frame_rms, _EPS))
        active_mask = frame_rms_db > float(cfg.flatness_active_db)

        if np.any(total_mask):
            p_pos = np.maximum(power[:, total_mask], 1e-20)
            geo_mean = np.exp(np.mean(np.log(p_pos), axis=1))
            arith_mean = np.mean(p_pos, axis=1)
            sfm = geo_mean / np.maximum(arith_mean, 1e-20)
            flatness_spikes = int(np.sum((sfm > float(cfg.flatness_sfm_threshold)) & active_mask))
        else:
            flatness_spikes = 0
    else:
        hf_ratio = 0.0
        flatness_spikes = 0

    m = CandidateMetrics(
        candidate_index=int(candidate_index),
        duration_s=dur_s,
        ref_dur_s=ref_dur_val,
        dur_ratio=dur_ratio,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        peak_float=peak_float,
        preclamp_peak=preclamp_val,
        clipping_ratio=clipping_ratio,
        hf_6_11k_ratio=hf_ratio,
        flatness_spikes=flatness_spikes,
        hit_max_mel_tokens=bool(hit_max_mel_tokens),
        has_nan_or_inf=False,
        is_empty=False,
        asr_cer=cer_val,
        text_len=resolved_text_len,
    )
    m.hard_failed, m.fail_reasons = evaluate_hard_gates(m, cfg)
    m.dsp_penalty, m.score_breakdown = score_candidate_dsp(m, cfg)
    return m


def select_best_candidate(
    candidates: Sequence[CandidateMetrics],
    config: Optional[SelectorConfig] = None,
) -> SelectionResult:
    """Apply hard gates first, then rank surviving candidates by calibrated DSP penalty.

    If all candidates fail hard gates, returns ``all_failed=True``, ``status="all_failed"``,
    and ``selected_index=None`` (exposing ``best_fallback_index`` for audit only).
    """
    cfg = config if config is not None else SelectorConfig()
    if not candidates:
        return SelectionResult(
            selected_index=None,
            all_failed=True,
            status="all_failed",
            candidates=[],
            winning_metrics=None,
            best_fallback_index=None,
        )

    evaluated: List[CandidateMetrics] = []
    for pos, cand in enumerate(candidates):
        idx = int(cand.candidate_index) if cand.candidate_index is not None else pos
        item = replace(cand, candidate_index=idx)
        item.hard_failed, item.fail_reasons = evaluate_hard_gates(item, cfg)
        item.dsp_penalty, item.score_breakdown = score_candidate_dsp(item, cfg)
        evaluated.append(item)

    survivors = [c for c in evaluated if not c.hard_failed]
    if not survivors:
        # Pick best fallback strictly for audit: prefer non-empty/finite, fewest fail reasons, lowest DSP penalty
        fallback = min(
            evaluated,
            key=lambda c: (
                1 if (c.is_empty or c.has_nan_or_inf) else 0,
                len(c.fail_reasons),
                c.dsp_penalty,
                c.candidate_index,
            ),
        )
        return SelectionResult(
            selected_index=None,
            all_failed=True,
            status="all_failed",
            candidates=evaluated,
            winning_metrics=None,
            best_fallback_index=fallback.candidate_index,
        )

    winner = min(survivors, key=lambda c: (c.dsp_penalty, c.candidate_index))
    return SelectionResult(
        selected_index=winner.candidate_index,
        all_failed=False,
        status="ok",
        candidates=evaluated,
        winning_metrics=winner,
        best_fallback_index=None,
        candidate_index=winner.candidate_index,
    )


class BestOfNRunner:
    """Expands a single ``DubbingJob`` (or ``SynthesisParams``) into a B=N micro-batch and selects the best candidate.

    Policy guarantees:
      - Never overrides or strips ``emo_alpha`` (preserves caller-specified value).
      - Never auto-skips non-verbal lines.
      - Requests ``export_codes=True`` on every candidate so the winning candidate's
        discrete speech codes and SHA-256 digest are recorded for deterministic replay.
      - Runs all N candidates in a single ``B=N`` micro-batch via ``engine.synthesize_batch``
        when all candidates share identical decoding hyperparameters (e.g. ``temperature=0.6``).
    """

    def __init__(
        self,
        engine: Any,
        config: Optional[SelectorConfig] = None,
        num_candidates: int = 4,
        temperature: float = 0.6,
        temperatures: Optional[Sequence[float]] = None,
        repetition_penalty: Optional[float] = None,
        asr_cer_fn: Optional[Callable[[bytes, str], Optional[float]]] = None,
    ) -> None:
        if int(num_candidates) < 1:
            raise ValueError("num_candidates must be >= 1")
        if temperatures is not None and len(temperatures) != int(num_candidates):
            raise ValueError(
                f"temperatures length ({len(temperatures)}) must match num_candidates ({num_candidates})"
            )
        self.engine = engine
        self.config = config if config is not None else SelectorConfig()
        self.num_candidates = int(num_candidates)
        self.temperature = float(temperature)
        self.temperatures = [float(t) for t in temperatures] if temperatures is not None else None
        self.repetition_penalty = (
            float(repetition_penalty) if repetition_penalty is not None else None
        )
        self.asr_cer_fn = asr_cer_fn

    def _build_candidate_params(
        self,
        job: Union[DubbingJob, SynthesisParams],
    ) -> Tuple[List[SynthesisParams], Optional[str]]:
        if isinstance(job, DubbingJob):
            base = job.to_synthesis_params()
            final_output_path = job.output_path
        elif isinstance(job, SynthesisParams):
            base = job
            final_output_path = job.output_path
        else:
            raise TypeError(f"Expected DubbingJob or SynthesisParams, got {type(job).__name__}")

        base_seed = int(base.seed) if base.seed is not None else 0
        rep_pen = (
            self.repetition_penalty
            if self.repetition_penalty is not None
            else base.repetition_penalty
        )
        temps = (
            self.temperatures
            if self.temperatures is not None
            else [self.temperature] * self.num_candidates
        )

        params_list: List[SynthesisParams] = []
        for i in range(self.num_candidates):
            params_list.append(
                SynthesisParams(
                    text=base.text,
                    spk_audio_prompt=base.spk_audio_prompt,
                    emo_audio_prompt=base.emo_audio_prompt,
                    emo_alpha=base.emo_alpha,  # Preserve caller-specified emo_alpha
                    cfg_rate=base.cfg_rate,
                    repetition_penalty=rep_pen,
                    num_beams=base.num_beams,
                    diffusion_steps=base.diffusion_steps,
                    seed=base_seed + i,
                    do_sample=True,
                    strict_deterministic=False,
                    top_p=base.top_p,
                    top_k=base.top_k,
                    temperature=temps[i],
                    length_penalty=base.length_penalty,
                    max_mel_tokens=base.max_mel_tokens,
                    max_text_tokens_per_segment=base.max_text_tokens_per_segment,
                    interval_silence_ms=base.interval_silence_ms,
                    output_path=None,  # Write only winning WAV after selection
                    injected_codes=None,
                    export_codes=True,
                )
            )
        return params_list, final_output_path

    def run(
        self,
        job: Union[DubbingJob, SynthesisParams],
        ref_dur_s: Optional[float] = None,
    ) -> SelectionResult:
        """Synthesize N candidates in a single micro-batch and select the best candidate."""
        t0 = time.perf_counter()
        candidate_params, final_output_path = self._build_candidate_params(job)

        t_synth0 = time.perf_counter()
        if hasattr(self.engine, "synthesize_batch") and callable(self.engine.synthesize_batch):
            synth_results: List[SynthesisResult] = list(
                self.engine.synthesize_batch(
                    candidate_params,
                    max_batch_size=self.num_candidates,
                )
            )
        else:
            synth_results = [self.engine.synthesize(p) for p in candidate_params]
        synth_s = time.perf_counter() - t_synth0

        if len(synth_results) != len(candidate_params):
            raise RuntimeError(
                f"Engine returned {len(synth_results)} results for {len(candidate_params)} candidates."
            )

        t_score0 = time.perf_counter()
        metrics_list: List[CandidateMetrics] = []
        candidate_audit: List[Dict[str, Any]] = []
        text_str = candidate_params[0].text
        text_len = len(text_str.strip())

        for idx, (params_i, res_i) in enumerate(zip(candidate_params, synth_results)):
            ev = res_i.save_evidence or {}
            wav_arr, sr = decode_wav_bytes_float32(res_i.wav_bytes)
            preclamp_raw = ev.get("preclamp_peak_float")
            preclamp_peak = float(preclamp_raw) if preclamp_raw is not None else None
            hit_max = bool(ev.get("hit_max_mel_tokens", False))

            cer_i: Optional[float] = None
            if self.asr_cer_fn is not None and res_i.wav_bytes:
                cer_val = self.asr_cer_fn(res_i.wav_bytes, text_str)
                cer_i = float(cer_val) if cer_val is not None else None

            m_i = compute_candidate_metrics(
                wav=wav_arr,
                sr=sr,
                ref_dur_s=ref_dur_s,
                hit_max_mel_tokens=hit_max,
                preclamp_peak=preclamp_peak,
                asr_cer=cer_i,
                text_len=text_len,
                candidate_index=idx,
                config=self.config,
            )
            metrics_list.append(m_i)

            exported_i = ev.get("exported_codes")
            codes_sha_i = (
                compute_codes_sha256(exported_i)
                if exported_i is not None
                else str(ev.get("code_sha256", ""))
            )
            batch_seed_i = ev.get("batch_seed")
            if batch_seed_i is None:
                batch_seed_i = candidate_params[0].seed

            candidate_audit.append(
                {
                    "candidate_index": idx,
                    "seed": params_i.seed,
                    "batch_seed": batch_seed_i,
                    "temperature": params_i.temperature,
                    "repetition_penalty": params_i.repetition_penalty,
                    "codes_sha256": codes_sha_i,
                    "code_len": ev.get("code_len"),
                    "has_exported_codes": exported_i is not None,
                    "metrics": m_i.to_dict(),
                }
            )

        selection = select_best_candidate(metrics_list, config=self.config)
        score_s = time.perf_counter() - t_score0
        total_s = time.perf_counter() - t0

        selection.candidate_audit = candidate_audit
        selection.timings = {
            "synth_batch_s": synth_s,
            "score_select_s": score_s,
            "total_s": total_s,
        }

        if not selection.all_failed and selection.selected_index is not None:
            win_idx = int(selection.selected_index)
            win_res = synth_results[win_idx]
            win_params = candidate_params[win_idx]
            win_ev = dict(win_res.save_evidence or {})
            exported_codes = win_ev.get("exported_codes")
            codes_sha = (
                compute_codes_sha256(exported_codes)
                if exported_codes is not None
                else str(win_ev.get("code_sha256", ""))
            )
            batch_seed = win_ev.get("batch_seed")
            if batch_seed is None:
                batch_seed = candidate_params[0].seed

            selection.wav_bytes = win_res.wav_bytes
            selection.sampling_rate = int(win_res.sampling_rate)
            selection.duration = float(win_res.duration)
            selection.exported_codes = (
                [[int(c) for c in seg] for seg in exported_codes]
                if exported_codes is not None
                else None
            )
            selection.codes_sha256 = codes_sha
            selection.candidate_index = win_idx
            selection.batch_seed = int(batch_seed) if batch_seed is not None else None
            selection.seed = int(win_params.seed)
            selection.temperature = float(win_params.temperature)
            selection.repetition_penalty = (
                float(win_params.repetition_penalty)
                if win_params.repetition_penalty is not None
                else None
            )
            selection.save_evidence = win_ev

            if final_output_path:
                out_path = Path(final_output_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(win_res.wav_bytes)
        else:
            # Explicit all-fail: never pretend a broken candidate passed or write final_output_path
            selection.wav_bytes = None
            selection.exported_codes = None
            selection.codes_sha256 = ""
            selection.candidate_index = None

        return selection


def synthesize_best_of_n(
    engine: Any,
    job: Union[DubbingJob, SynthesisParams],
    *,
    num_candidates: int = 4,
    temperature: float = 0.6,
    temperatures: Optional[Sequence[float]] = None,
    repetition_penalty: Optional[float] = None,
    ref_dur_s: Optional[float] = None,
    config: Optional[SelectorConfig] = None,
    asr_cer_fn: Optional[Callable[[bytes, str], Optional[float]]] = None,
) -> SelectionResult:
    """Convenience helper wrapping ``BestOfNRunner.run()`` for a single job."""
    runner = BestOfNRunner(
        engine=engine,
        config=config,
        num_candidates=num_candidates,
        temperature=temperature,
        temperatures=temperatures,
        repetition_penalty=repetition_penalty,
        asr_cer_fn=asr_cer_fn,
    )
    return runner.run(job, ref_dur_s=ref_dur_s)
