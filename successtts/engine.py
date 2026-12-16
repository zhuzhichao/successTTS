"""Core IndexTTS 2.0 derivative engine wrapper with caching, CFM hoisting, and peak limiting."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import sys
import time
import types
import wave
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .batching import (
    build_gpt_latent_attention_mask,
    cfm_solve_euler_batched,
    extract_code_lengths,
    pad_cat_conditions,
    pad_cond_embeddings,
    pad_ref_mels,
    pad_text_tokens,
)
from .frontend import (
    DEFAULT_PINYIN_VOCAB_PATH,
    V2FrontendAdapter,
    resolve_glossary_path,
)
from .profiles import HardwareProfile, get_profile

SAVE_POLICY_ID = "pre_pcm_peak_limit_v2"
SAVE_POLICY_TARGET_PEAK = 0.8899
SAVE_POLICY_MAX_FLOAT_PEAK = 0.89
DEFAULT_SAMPLING_RATE = 22050

logger = logging.getLogger(__name__)


class SuccessTTSOOMError(RuntimeError):
    """Raised when GPU/accelerator memory is exhausted during synthesis.

    Platform schedulers can catch this specifically (e.g. on 8GB handheld nodes)
    to fall back / reschedule the utterance onto a higher-VRAM PC node.
    """


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a CUDA/ROCm/accelerator out-of-memory error."""
    if isinstance(exc, SuccessTTSOOMError):
        return True
    try:
        import torch  # type: ignore

        oom_types = []
        if hasattr(torch, "OutOfMemoryError"):
            oom_types.append(torch.OutOfMemoryError)
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and hasattr(cuda_mod, "OutOfMemoryError"):
            oom_types.append(cuda_mod.OutOfMemoryError)
        if oom_types and isinstance(exc, tuple(oom_types)):
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower()


def _compute_code_sha256(codes: Sequence[int]) -> str:
    """Compute a deterministic SHA-256 hex digest for a discrete speech-code sequence."""
    payload = ",".join(str(int(c)) for c in codes).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _combine_code_sha256(seg_hashes: Sequence[str]) -> str:
    """Combine per-segment code SHA-256 digests into a single utterance-level digest."""
    if not seg_hashes:
        return ""
    if len(seg_hashes) == 1:
        return seg_hashes[0]
    return hashlib.sha256("|".join(seg_hashes).encode("utf-8")).hexdigest()


def _detach_value(value: Any) -> Any:
    """Recursively detach PyTorch tensors (if present) so no autograd graph leaks into cache."""
    if hasattr(value, "detach") and callable(value.detach):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach_value(v) for v in value)
    if isinstance(value, list):
        return [_detach_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _detach_value(v) for k, v in value.items()}
    return value


class LRUTensorCache:
    """Bounded LRU cache that detaches stored tensors and tracks hit/miss stats."""

    def __init__(self, maxsize: int = 64) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = int(maxsize)
        self._store: "OrderedDict[str, Any]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> Optional[Any]:
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return None

    def put(self, key: str, value: Any) -> Any:
        detached = _detach_value(value)
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = detached
        else:
            self._store[key] = detached
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)
                self.evictions += 1
        return detached

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def stats(self) -> Dict[str, int]:
        return {
            "size": len(self._store),
            "maxsize": self.maxsize,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


def _to_1d_float32_numpy(segment: Any) -> np.ndarray:
    """Convert a torch.Tensor or array-like audio segment into contiguous 1D float32 numpy array."""
    if hasattr(segment, "detach") and callable(segment.detach):
        arr = segment.detach().cpu().float().numpy()
    else:
        arr = np.asarray(segment, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def apply_pre_pcm_peak_limit_v2(
    segments: Sequence[Any],
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    interval_silence_ms: int = 0,
    target_peak: float = SAVE_POLICY_TARGET_PEAK,
    max_float_peak: float = SAVE_POLICY_MAX_FLOAT_PEAK,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply ``pre_pcm_peak_limit_v2`` per-segment peak limiting and convert to PCM16 int16.

    Targets ``0.8899`` before scaling by ``32767.0`` so negative-peak quantization
    never exceeds the ``0.89`` policy threshold.
    """
    if not segments:
        empty = np.zeros(0, dtype=np.int16)
        evidence = {
            "policy_id": SAVE_POLICY_ID,
            "max_float_peak": float(max_float_peak),
            "target_float_peak": float(target_peak),
            "segments": [],
            "preclamp_peak_float": 0.0,
            "applied_gain": 1.0,
            "post_gain_peak_float": 0.0,
            "saved_pcm_peak_float": 0.0,
            "saved_pcm_peak_value": 0.0,
            "sampling_rate": int(sampling_rate),
            "frames": 0,
        }
        return empty, evidence

    silence_samples = int(sampling_rate * max(0, interval_silence_ms) / 1000.0)
    silence = np.zeros(silence_samples, dtype=np.float32) if silence_samples > 0 else None

    pcm_chunks: List[np.ndarray] = []
    evidence_segments: List[Dict[str, Any]] = []

    for seg_idx, raw_seg in enumerate(segments):
        wav = _to_1d_float32_numpy(raw_seg)
        pre_peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
        gain = min(1.0, float(target_peak) / max(pre_peak, 1e-9))
        scaled = wav * gain
        post_peak = float(np.max(np.abs(scaled))) if scaled.size > 0 else 0.0

        evidence_segments.append(
            {
                "segment_index": int(seg_idx),
                "preclamp_peak_float": pre_peak,
                "applied_gain": gain,
                "post_gain_peak_float": post_peak,
            }
        )
        pcm_float = np.clip(scaled * 32767.0, -32767.0, 32767.0)
        pcm_chunks.append(pcm_float)
        if silence is not None and seg_idx < len(segments) - 1:
            pcm_chunks.append(silence)

    merged_float = np.concatenate(pcm_chunks, axis=0)
    pcm16 = np.rint(merged_float).astype(np.int16)
    saved_pcm_peak = float(np.max(np.abs(pcm16.astype(np.float32)))) if pcm16.size > 0 else 0.0

    evidence = {
        "policy_id": SAVE_POLICY_ID,
        "max_float_peak": float(max_float_peak),
        "target_float_peak": float(target_peak),
        "segments": evidence_segments,
        "preclamp_peak_float": max((x["preclamp_peak_float"] for x in evidence_segments), default=0.0),
        "applied_gain": min((x["applied_gain"] for x in evidence_segments), default=1.0),
        "post_gain_peak_float": max((x["post_gain_peak_float"] for x in evidence_segments), default=0.0),
        "saved_pcm_peak_float": saved_pcm_peak / 32767.0,
        "saved_pcm_peak_value": saved_pcm_peak,
        "sampling_rate": int(sampling_rate),
        "frames": int(pcm16.shape[0]),
    }
    return pcm16, evidence


def encode_pcm16_wav_bytes(
    pcm16: np.ndarray,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
) -> bytes:
    """Encode mono 16-bit PCM numpy array directly into in-memory WAV bytes."""
    pcm16_arr = np.ascontiguousarray(pcm16, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sampling_rate))
        wf.writeframes(pcm16_arr.tobytes())
    return buf.getvalue()


def _can_vectorize_wavenet(wavenet: Any) -> Optional[List[int]]:
    """Return per-layer symmetric reflect padding ``p`` if ``wavenet`` matches upstream ``WN`` + ``SConv1d``.

    Restricts the fast vectorized path strictly to the verified upstream ``WN`` architecture
    (``in_layers`` with ``SConv1d(stride=1, causal=False, pad_mode='reflect')`` and odd effective
    kernel size, ``res_skip_layers`` and optional ``cond_layer`` with ``kernel_size=1, stride=1``).
    Any custom or non-matching module safely falls back to per-item slicing.
    """
    required = ("in_layers", "res_skip_layers", "n_layers", "hidden_channels", "drop")
    if not all(hasattr(wavenet, attr) for attr in required):
        return None
    if getattr(type(wavenet), "__name__", "") != "WN":
        return None
    in_layers = wavenet.in_layers
    res_skip_layers = wavenet.res_skip_layers
    n_layers = int(wavenet.n_layers)
    if len(in_layers) != n_layers or len(res_skip_layers) != n_layers:
        return None

    # Verify optional cond_layer and all res_skip_layers are 1x1 stride-1 convolutions
    cond_layer = getattr(wavenet, "cond_layer", None)
    if cond_layer is not None:
        raw_cond = getattr(getattr(cond_layer, "conv", None), "conv", None)
        if raw_cond is None or int(raw_cond.kernel_size[0]) != 1 or int(raw_cond.stride[0]) != 1:
            return None
    for rs_layer in res_skip_layers:
        raw_rs = getattr(getattr(rs_layer, "conv", None), "conv", None)
        if raw_rs is None or int(raw_rs.kernel_size[0]) != 1 or int(raw_rs.stride[0]) != 1:
            return None

    pads: List[int] = []
    for layer in in_layers:
        if getattr(layer, "causal", True) is not False:
            return None
        if getattr(layer, "pad_mode", None) != "reflect":
            return None
        norm_conv = getattr(layer, "conv", None)
        raw_conv = getattr(norm_conv, "conv", None) if norm_conv is not None else None
        if raw_conv is None:
            return None
        ks = int(raw_conv.kernel_size[0])
        stride = int(raw_conv.stride[0])
        dil = int(raw_conv.dilation[0])
        eff_k = (ks - 1) * dil + 1
        if stride != 1 or eff_k % 2 != 1:
            return None
        pads.append((eff_k - 1) // 2)
    return pads


def _build_exact_reflect_gather_plan(lens: Any, max_t: int, pad: int) -> Tuple[Any, Any]:
    """Build pure-GPU ``(safe_idx, valid_src_mask)`` matching upstream ``encodec.pad1d(..., 'reflect')``.

    Exact for ALL lengths ``L >= 1``, including ultra-short ``L <= pad`` where upstream ``pad1d``
    zero-pads on the right to ``eff_L = max(L, pad + 1)`` before reflecting and slicing back.
    Zero host-device sync (``.item()`` is never called).
    """
    import torch  # type: ignore

    pos = torch.arange(-pad, max_t + pad, device=lens.device, dtype=torch.long).unsqueeze(0)
    eff_last = (lens - 1).clamp(min=pad).unsqueeze(1)  # (B, 1), virtual length = max(L, pad + 1)
    idx = pos.abs()
    idx = torch.where(pos > eff_last, 2 * eff_last - pos, idx)
    # Any reflected coordinate landing in [L, eff_L - 1] (or < 0 for far out-of-range padding) is zero
    valid_src = (idx >= 0) & (idx < lens.unsqueeze(1))
    safe_idx = idx.clamp(min=0, max=max(0, max_t - 1))
    return safe_idx.unsqueeze(1), valid_src.unsqueeze(1)


def patch_cfm_wavenet_exact_batch(cfm: Any) -> bool:
    """Patch DiT's ``wavenet.forward`` so heterogeneous ``B > 1`` batches reflect-pad each
    item at its exact valid frame length ``x_lens[b]`` with zero per-sample Python loops.

    Upstream IndexTTS2's WaveNet uses ``SConv1d(..., pad_mode='reflect')`` across 8
    layers and invokes layer 0 without masking right-padded frames. Under ``B > 1``
    heterogeneous lengths, non-zero/padded frames replace the true reflect boundary
    and bleed across all 25 Euler ODE steps into valid frames (causing up to 0.92 max
    waveform divergence on 1-4 char short lines and audible tail echo/hollowness).

    Fast vectorized path (verified upstream ``WN`` + ``SConv1d``):
      - Computes per-sample reflect-pad ``torch.gather`` indices + virtual zero-pad mask
        purely on GPU (exact for all ``L >= 1`` including ``L <= pad``, zero ``.item()``
        host-device sync, single batched ``Conv1d`` per layer).
    Fallback path (custom/mock WaveNet modules):
      - Slices heterogeneous ``B > 1`` inputs per sample to ``x_lens[b]``.

    Idempotent: safe to call multiple times.
    """
    if cfm is None:
        return False
    estimator = getattr(cfm, "estimator", None)
    wavenet = getattr(estimator, "wavenet", None) if estimator is not None else None
    if wavenet is None or not hasattr(wavenet, "forward"):
        return False
    if getattr(wavenet, "_successtts_exact_batch_patched", False):
        return False

    orig_forward = wavenet.forward
    layer_pads = _can_vectorize_wavenet(wavenet)

    if layer_pads is not None:
        def _vectorized_wavenet_forward(self_wn: Any, x: Any, x_mask: Any, g: Any = None, **kwargs: Any) -> Any:
            import torch  # type: ignore

            if x_mask is None or x.ndim < 3 or int(x.shape[0]) <= 1:
                return orig_forward(x, x_mask, g=g, **kwargs)

            bsz, channels, max_t = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            hidden = int(self_wn.hidden_channels)
            lens = x_mask[:, 0, :].long().sum(dim=-1)  # (B,) pure GPU, no host sync

            # Precompute gather plan once per unique pad value (all 8 layers share pad=2 in IndexTTS2)
            gather_by_pad: Dict[int, Tuple[Any, Any]] = {}
            for p in layer_pads:
                if p > 0 and p not in gather_by_pad:
                    safe_idx, valid_src = _build_exact_reflect_gather_plan(lens, max_t, p)
                    gather_by_pad[p] = (
                        safe_idx.expand(bsz, channels, max_t + 2 * p),
                        valid_src.to(dtype=x.dtype),
                    )

            output = torch.zeros_like(x)
            if g is not None:
                g = self_wn.cond_layer(g)

            for i in range(int(self_wn.n_layers)):
                p = layer_pads[i]
                in_layer = self_wn.in_layers[i]
                if p > 0:
                    safe_idx_exp, valid_src_f = gather_by_pad[p]
                    x_pad = torch.gather(x, 2, safe_idx_exp) * valid_src_f
                    x_in = in_layer.conv(x_pad)
                else:
                    x_in = in_layer.conv(x)

                if g is not None:
                    cond_offset = i * 2 * hidden
                    g_l = g[:, cond_offset : cond_offset + 2 * hidden, :]
                    in_act = x_in + g_l
                else:
                    in_act = x_in

                t_act = torch.tanh(in_act[:, :hidden, :])
                s_act = torch.sigmoid(in_act[:, hidden:, :])
                acts = self_wn.drop(t_act * s_act)

                res_skip_acts = self_wn.res_skip_layers[i](acts)
                if i < int(self_wn.n_layers) - 1:
                    x = (x + res_skip_acts[:, :hidden, :]) * x_mask
                    output = output + res_skip_acts[:, hidden:, :]
                else:
                    output = output + res_skip_acts

            return output * x_mask

        wavenet.forward = types.MethodType(_vectorized_wavenet_forward, wavenet)
        setattr(wavenet, "_successtts_exact_batch_mode", "vectorized_gather")
        logger.info(
            "Patched S2Mel DiT wavenet.forward with vectorized GPU reflect-pad gather (pads=%s).",
            layer_pads,
        )
    else:
        def _sliced_wavenet_forward(self_wn: Any, x: Any, x_mask: Any, g: Any = None, **kwargs: Any) -> Any:
            import torch  # type: ignore

            if x_mask is None or x.ndim < 3 or int(x.shape[0]) <= 1:
                return orig_forward(x, x_mask, g=g, **kwargs)
            bsz, _, max_t = x.shape
            lens = x_mask[:, 0, :].long().sum(dim=-1)
            if bool((lens == max_t).all().item()):
                return orig_forward(x, x_mask, g=g, **kwargs)
            out = torch.zeros_like(x)
            for b in range(int(bsz)):
                lb = int(lens[b].item())
                if lb <= 0:
                    continue
                gb = None if g is None else g[b : b + 1]
                out[b : b + 1, :, :lb] = orig_forward(
                    x[b : b + 1, :, :lb],
                    x_mask[b : b + 1, :, :lb],
                    g=gb,
                    **kwargs,
                )
            return out

        wavenet.forward = types.MethodType(_sliced_wavenet_forward, wavenet)
        setattr(wavenet, "_successtts_exact_batch_mode", "per_item_slice")
        logger.info("Patched S2Mel DiT wavenet.forward with per-item slice reflect-pad fallback.")

    setattr(wavenet, "_successtts_exact_batch_patched", True)
    return True


def patch_cfm_solve_euler(cfm_module: Any) -> bool:
    """Patch IndexTTS2 CFM ``solve_euler`` to hoist loop-invariant CFG tensors outside the Euler loop.

    Returns:
        True if patched successfully, False if ``cfm_module`` lacks ``solve_euler``.
    """
    if cfm_module is None or not hasattr(cfm_module, "solve_euler"):
        return False
    if getattr(cfm_module, "_successtts_euler_patched", False):
        return True

    def _optimized_solve_euler(
        self,
        x,
        x_lens,
        prompt,
        mu,
        style,
        f0,
        t_span,
        inference_cfg_rate=0.5,
        prompt_lens=None,
    ):
        return cfm_solve_euler_batched(
            estimator_fn=self.estimator,
            x=x,
            x_lens=x_lens,
            prompt=prompt,
            mu=mu,
            style=style,
            t_span=t_span,
            inference_cfg_rate=inference_cfg_rate,
            zero_prompt_speech_token=bool(getattr(self, "zero_prompt_speech_token", False)),
            prompt_lens=prompt_lens,
        )

    cfm_module.solve_euler = types.MethodType(_optimized_solve_euler, cfm_module)
    cfm_module._successtts_euler_patched = True
    return True


def patch_gpt_conditioning_exact_batch(gpt_module: Any) -> bool:
    """Wrap ``gpt.get_conditioning`` and ``gpt.get_emo_conditioning`` for exact B>1 parity.

    Upstream ``ConformerEncoder.ConvolutionModule`` applies ``pointwise_conv1`` (with bias)
    after ``masked_fill_(~mask_pad, 0.0)`` without re-masking before ``depthwise_conv``
    (kernel_size=15), leaking ~1e-2..7e-2 bias into padded batch rows. When ``B > 1`` and
    ``cond_mel_lengths`` are unequal, running the conditioning encoder per-sample (``B=1``)
    and concatenating eliminates this padding leak to machine epsilon at <2ms/batch cost.
    """
    if gpt_module is None:
        return False
    if getattr(gpt_module, "_successtts_cond_patched", False):
        return True

    patched_any = False

    def _wrap_cond_fn(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
        def _exact_cond(self, speech_conditioning_input, cond_mel_lengths=None):
            import torch

            if (
                cond_mel_lengths is not None
                and hasattr(speech_conditioning_input, "ndim")
                and speech_conditioning_input.ndim == 3
                and int(speech_conditioning_input.shape[0]) > 1
                and int(cond_mel_lengths.min().item()) != int(cond_mel_lengths.max().item())
            ):
                parts = []
                for idx in range(int(speech_conditioning_input.shape[0])):
                    length_i = int(cond_mel_lengths[idx].item())
                    parts.append(
                        orig_fn(
                            speech_conditioning_input[idx : idx + 1, :, :length_i],
                            cond_mel_lengths[idx : idx + 1],
                        )
                    )
                return torch.cat(parts, dim=0)
            return orig_fn(speech_conditioning_input, cond_mel_lengths)

        return _exact_cond

    for attr_name in ("get_conditioning", "get_emo_conditioning"):
        orig_method = getattr(gpt_module, attr_name, None)
        if callable(orig_method):
            setattr(gpt_module, attr_name, types.MethodType(_wrap_cond_fn(orig_method), gpt_module))
            patched_any = True

    if patched_any:
        gpt_module._successtts_cond_patched = True
    return patched_any


def _file_cache_key(path: str) -> str:
    """Stable cache key for a reference audio file incorporating ``(abs_path, st_mtime_ns, st_size)``.

    Falls back to the resolved/original path when the file does not exist on disk
    (e.g., in offline mock tests).
    """
    try:
        resolved = os.path.realpath(path)
    except OSError:
        resolved = path
    try:
        st = os.stat(resolved)
        return f"{resolved}|mtime={st.st_mtime_ns}|size={st.st_size}"
    except OSError:
        return resolved


_canonical_audio_key = _file_cache_key


def _generate_cfm_noise(
    in_channels: int,
    x_lens: Any,
    total_t: int,
    device: Any,
    seeds: Optional[Sequence[Optional[int]]] = None,
) -> Any:
    """Generate initial CFM noise ``(B, C, total_t)`` with optional per-sample ``torch.Generator``.

    Each sample ``i`` draws ``(1, C, x_lens[i])`` independently so that valid frames
    ``[:, :, :x_lens[i]]`` are bit-for-bit identical between ``B == 1`` and ``B > 1``
    when the same per-sample seed is supplied.
    """
    import torch

    bsz = int(x_lens.shape[0])
    z = torch.zeros((bsz, int(in_channels), int(total_t)), device=device)
    for i in range(bsz):
        xl = int(x_lens[i].item())
        if xl <= 0:
            continue
        seed_i = seeds[i] if (seeds is not None and i < len(seeds)) else None
        if seed_i is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed_i))
            z_i = torch.randn((1, int(in_channels), xl), generator=gen, dtype=torch.float32).to(device)
        else:
            z_i = torch.randn((1, int(in_channels), xl), device=device)
        z[i : i + 1, :, :xl] = z_i
    return z


@dataclass
class SynthesisParams:
    """Per-utterance synthesis parameters."""

    text: str
    spk_audio_prompt: str
    emo_audio_prompt: Optional[str] = None
    emo_alpha: Optional[float] = None
    cfg_rate: Optional[float] = None
    repetition_penalty: Optional[float] = None
    num_beams: Optional[int] = None
    diffusion_steps: Optional[int] = None
    seed: int = 0
    do_sample: bool = True
    strict_deterministic: bool = False
    top_p: float = 0.8
    top_k: int = 30
    temperature: float = 0.8
    length_penalty: float = 0.0
    max_mel_tokens: int = 1500
    max_text_tokens_per_segment: int = 120
    interval_silence_ms: int = 200
    output_path: Optional[str] = None
    injected_codes: Optional[List[List[int]]] = None
    export_codes: bool = False


@dataclass
class SynthesisResult:
    """Result returned by ``SuccessTTSEngine.synthesize``."""

    wav_bytes: bytes
    sampling_rate: int
    duration: float
    seed: int
    save_evidence: Dict[str, Any]
    timings: Dict[str, float] = field(default_factory=dict)


class SuccessTTSEngine:
    """High-performance wrapper around upstream ``IndexTTS2`` for game dubbing.

    Features:
      - Dynamic loading of upstream ``IndexTTS2`` via ``indextts_repo_dir``.
      - ``torch.no_grad()`` + ``.detach()`` multi-slot LRU caches (default 64 slots)
        for speaker and emotion conditioning.
      - Eliminates redundant ``get_emb`` pass when ``emo_audio_prompt == spk_audio_prompt``
        (or ``emo_audio_prompt is None``).
      - Hoists CFG constants outside CFM ``solve_euler`` diffusion loop.
      - Per-call configurable ``repetition_penalty``, ``emo_alpha``, ``cfg_rate``, ``num_beams``.
      - In-memory WAV output with ``pre_pcm_peak_limit_v2`` peak limiting & audit evidence.
    """

    def __init__(
        self,
        profile: Union[str, HardwareProfile] = "pc_16g",
        model_dir: Optional[Union[str, Path]] = None,
        cfg_path: Optional[Union[str, Path]] = None,
        indextts_repo_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        lazy_load: bool = False,
        text_preprocessor: Optional[Callable[[str], str]] = None,
        frontend_v2: bool = False,
        glossary_path: Optional[Union[str, Path]] = None,
        pinyin_vocab_path: Optional[Union[str, Path]] = None,
        frontend_adapter: Optional[V2FrontendAdapter] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.profile: HardwareProfile = get_profile(profile)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.cfg_path = (
            Path(cfg_path)
            if cfg_path is not None
            else (self.model_dir / "config.yaml" if self.model_dir is not None else None)
        )
        self.indextts_repo_dir = Path(indextts_repo_dir) if indextts_repo_dir is not None else None
        self.device = device
        self.text_preprocessor = text_preprocessor
        allowed_model_kwargs = {"aux_paths"}
        raw_kwargs = dict(model_kwargs) if model_kwargs is not None else {}
        disallowed = sorted(set(raw_kwargs) - allowed_model_kwargs)
        if disallowed:
            raise ValueError(
                f"model_kwargs only permits {sorted(allowed_model_kwargs)}; got unsupported keys: {', '.join(disallowed)}"
            )
        self.model_kwargs: Dict[str, Any] = raw_kwargs

        self.frontend_v2: bool = bool(frontend_v2 or frontend_adapter is not None)
        self.glossary_path: Optional[Path] = (
            resolve_glossary_path(glossary_path)
            if self.frontend_v2 or glossary_path is not None
            else None
        )
        if pinyin_vocab_path is not None:
            self.pinyin_vocab_path: Optional[Path] = Path(pinyin_vocab_path)
        else:
            self.pinyin_vocab_path = self._resolve_pinyin_vocab_path()

        if frontend_adapter is not None:
            self.frontend_adapter: Optional[V2FrontendAdapter] = frontend_adapter
            if self.frontend_adapter.glossary_path:
                self.glossary_path = Path(self.frontend_adapter.glossary_path)
        elif self.frontend_v2:
            self.frontend_adapter = V2FrontendAdapter(
                normalizer=None,
                sp_model=None,
                pinyin_vocab_path=str(self.pinyin_vocab_path) if self.pinyin_vocab_path is not None else None,
                glossary_path=str(self.glossary_path) if self.glossary_path is not None else None,
            )
        else:
            self.frontend_adapter = None

        self.spk_cache = LRUTensorCache(maxsize=self.profile.cache_size)
        self.emo_cache = LRUTensorCache(maxsize=self.profile.cache_size)
        self.model: Any = None
        self.infer_v2_sha256: str = self._compute_infer_v2_sha256()

        if not lazy_load:
            self.load()

    @property
    def actual_use_fp16(self) -> bool:
        """Effective GPT/backbone FP16 precision reported by the loaded model or profile."""
        if self.model is not None:
            if hasattr(self.model, "use_fp16"):
                return bool(getattr(self.model, "use_fp16"))
            if hasattr(self.model, "dtype"):
                dtype = getattr(self.model, "dtype")
                return str(dtype).endswith("float16")
        return bool(self.profile.use_fp16)

    @property
    def actual_s2mel_fp16(self) -> bool:
        """Effective S2Mel/CFM FP16 precision governed by the active hardware profile and model."""
        if self.model is not None and not self.actual_use_fp16:
            return False
        return bool(self.profile.s2mel_fp16)

    def _resolve_pinyin_vocab_path(self) -> Optional[Path]:
        candidates: List[Path] = []
        if self.model_dir is not None:
            candidates.append(self.model_dir / "pinyin.vocab")
        if self.indextts_repo_dir is not None:
            candidates.append(self.indextts_repo_dir / "checkpoints" / "pinyin.vocab")
        try:
            import importlib.util

            spec = importlib.util.find_spec("indextts")
            if spec is not None and spec.origin:
                repo_root = Path(spec.origin).resolve().parent.parent
                candidates.append(repo_root / "checkpoints" / "pinyin.vocab")
                candidates.append(repo_root / "indextts" / "utils" / "front" / "pinyin.vocab")
        except Exception:
            pass
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def _compute_infer_v2_sha256(self) -> str:
        if self.indextts_repo_dir is None:
            return ""
        infer_path = self.indextts_repo_dir / "indextts" / "infer_v2.py"
        try:
            return hashlib.sha256(infer_path.read_bytes()).hexdigest()
        except OSError:
            return ""

    def load(self) -> None:
        """Dynamically import upstream ``IndexTTS2`` and initialize weights/patches."""
        if self.model is not None:
            return
        if self.model_dir is None or self.cfg_path is None:
            raise ValueError("model_dir (and cfg_path) must be provided before calling load().")

        if self.indextts_repo_dir is not None:
            repo_str = str(self.indextts_repo_dir)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

        from indextts.infer_v2 import IndexTTS2  # type: ignore

        self.model = IndexTTS2(
            cfg_path=str(self.cfg_path),
            model_dir=str(self.model_dir),
            use_fp16=self.profile.use_fp16,
            device=self.device,
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_qwen_emo=self.profile.use_qwen_emo,
            **self.model_kwargs,
        )
        self.device = getattr(self.model, "device", self.device)

        s2mel_models = getattr(getattr(self.model, "s2mel", None), "models", None)
        cfm = s2mel_models["cfm"] if (s2mel_models is not None and "cfm" in s2mel_models) else None
        patch_cfm_solve_euler(cfm)
        patch_cfm_wavenet_exact_batch(cfm)
        patch_gpt_conditioning_exact_batch(getattr(self.model, "gpt", None))

        if self.frontend_adapter is not None:
            tok = getattr(self.model, "tokenizer", None)
            normalizer = getattr(tok, "normalizer", None) if tok is not None else getattr(self.model, "normalizer", None)
            sp_model = getattr(tok, "sp_model", None) if tok is not None else None
            self.frontend_adapter.attach_model_components(normalizer=normalizer, sp_model=sp_model)

    def preprocess_text_with_warnings(self, text: str) -> Tuple[str, List[str]]:
        """Thread-safe text preprocessing returning ``(processed_text, frontend_warnings)``."""
        if self.frontend_adapter is not None:
            self.profile.validate_text(text)
            processed = self.text_preprocessor(text) if self.text_preprocessor is not None else text
            processed, warnings_list = self.frontend_adapter.normalize_with_warnings(processed)
            if not processed or not processed.strip():
                raise ValueError("Preprocessed text must not be empty.")
            return processed, warnings_list

        processed = self.text_preprocessor(text) if self.text_preprocessor is not None else text
        self.profile.validate_text(processed)
        return processed, []

    def preprocess_text(self, text: str) -> str:
        """Apply optional v2 pronunciation/glossary frontend and validate against profile limits."""
        processed, _ = self.preprocess_text_with_warnings(text)
        return processed

    def prepare_cpu_inputs(
        self,
        text: str,
        spk_audio_prompt: str,
        emo_audio_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stage-1 CPU prefetch helper: run frontend v2 normalization/glossary and preload reference audio."""
        processed_text, frontend_warnings = self.preprocess_text_with_warnings(text)
        spk_key = _file_cache_key(spk_audio_prompt)
        emo_key = _file_cache_key(emo_audio_prompt) if emo_audio_prompt else spk_key
        same_emo_spk = emo_key == spk_key

        text_tokens: Optional[List[str]] = None
        if self.frontend_adapter is not None and self.frontend_adapter.sp_model is not None:
            text_tokens = self.frontend_adapter.tokenize_normalized(processed_text)

        prepared: Dict[str, Any] = {
            "text": processed_text,
            "raw_text": text,
            "frontend_v2_normalized": self.frontend_adapter is not None,
            "frontend_warnings": list(frontend_warnings),
            "text_tokens": text_tokens,
            "spk_key": spk_key,
            "emo_key": emo_key,
            "same_emo_spk": same_emo_spk,
            "spk_audio_16k": None,
            "spk_audio_22k": None,
            "emo_audio_16k": None,
        }

        if self.model is None:
            return prepared

        # Only perform disk I/O + resampling on cache misses
        if spk_key not in self.spk_cache:
            import torchaudio  # type: ignore

            audio, sr = self.model._load_and_cut_audio(spk_audio_prompt, 15, False)
            prepared["spk_audio_22k"] = torchaudio.transforms.Resample(sr, 22050)(audio)
            prepared["spk_audio_16k"] = torchaudio.transforms.Resample(sr, 16000)(audio)

        if not same_emo_spk and emo_key not in self.emo_cache and emo_audio_prompt:
            emo_audio, _ = self.model._load_and_cut_audio(emo_audio_prompt, 15, False, sr=16000)
            prepared["emo_audio_16k"] = emo_audio

        return prepared

    def _get_or_compute_spk_cond(
        self,
        spk_audio_prompt: str,
        preloaded: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any, Any, Any]:
        import torch  # type: ignore
        import torchaudio  # type: ignore

        spk_key = _file_cache_key(spk_audio_prompt)
        cached = self.spk_cache.get(spk_key)
        if cached is not None:
            return cached

        with torch.no_grad():
            if preloaded and preloaded.get("spk_audio_16k") is not None and preloaded.get("spk_audio_22k") is not None:
                audio_16k = preloaded["spk_audio_16k"]
                audio_22k = preloaded["spk_audio_22k"]
            else:
                audio, sr = self.model._load_and_cut_audio(spk_audio_prompt, 15, False)
                audio_22k = torchaudio.transforms.Resample(sr, 22050)(audio)
                audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio)

            inputs = self.model.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"].to(self.model.device)
            attention_mask = inputs["attention_mask"].to(self.model.device)
            spk_cond_emb = self.model.get_emb(input_features, attention_mask).detach()

            _, s_ref = self.model.semantic_codec.quantize(spk_cond_emb)
            ref_mel = self.model.mel_fn(audio_22k.to(spk_cond_emb.device).float()).detach()
            ref_target_lengths = torch.LongTensor([ref_mel.size(2)]).to(ref_mel.device)
            feat = torchaudio.compliance.kaldi.fbank(
                audio_16k.to(ref_mel.device),
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000,
            )
            feat = feat - feat.mean(dim=0, keepdim=True)
            style = self.model.campplus_model(feat.unsqueeze(0)).detach()
            prompt_condition = self.model.s2mel.models["length_regulator"](
                s_ref, ylens=ref_target_lengths, n_quantizers=3, f0=None
            )[0].detach()

        entry = (spk_cond_emb, style, prompt_condition, ref_mel)
        return self.spk_cache.put(spk_key, entry)

    def _get_or_compute_emo_cond(
        self,
        spk_audio_prompt: str,
        emo_audio_prompt: Optional[str],
        spk_cond_emb: Any,
        preloaded: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, bool]:
        """Return ``(emo_cond_emb, reused_spk_emb)``.

        Fixes the upstream bug where ``emo_audio_prompt == spk_audio_prompt`` triggered a
        redundant ``get_emb`` forward pass.
        """
        spk_key = _file_cache_key(spk_audio_prompt)
        if not emo_audio_prompt:
            return spk_cond_emb, True

        emo_key = _file_cache_key(emo_audio_prompt)
        if emo_key == spk_key:
            return spk_cond_emb, True

        cached = self.emo_cache.get(emo_key)
        if cached is not None:
            return cached, False

        import torch  # type: ignore

        with torch.no_grad():
            if preloaded and preloaded.get("emo_audio_16k") is not None:
                emo_audio = preloaded["emo_audio_16k"]
            else:
                emo_audio, _ = self.model._load_and_cut_audio(emo_audio_prompt, 15, False, sr=16000)
            emo_inputs = self.model.extract_features(emo_audio, sampling_rate=16000, return_tensors="pt")
            emo_input_features = emo_inputs["input_features"].to(self.model.device)
            emo_attention_mask = emo_inputs["attention_mask"].to(self.model.device)
            emo_cond_emb = self.model.get_emb(emo_input_features, emo_attention_mask).detach()

        return self.emo_cache.put(emo_key, emo_cond_emb), False

    def _get_speech_conditioning_latent(self, spk_cond_emb: Any, cond_lengths: Any) -> Any:
        """Compute GPT ``speech_conditioning_latent`` without running autoregressive decoding."""
        gpt = self.model.gpt
        if hasattr(gpt, "get_conditioning") and callable(gpt.get_conditioning):
            return gpt.get_conditioning(spk_cond_emb.transpose(1, 2), cond_lengths)
        return spk_cond_emb

    def synthesize_raw_segments(
        self,
        params: SynthesisParams,
        preloaded: Optional[Dict[str, Any]] = None,
        evidence_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """Run GPU synthesis and return per-segment float32 waveforms plus timing breakdown."""
        try:
            return self._synthesize_raw_segments_impl(
                params=params, preloaded=preloaded, evidence_out=evidence_out
            )
        except SuccessTTSOOMError:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                raise SuccessTTSOOMError(f"GPU out of memory during synthesis: {exc}") from exc
            raise

    def _synthesize_raw_segments_impl(
        self,
        params: SynthesisParams,
        preloaded: Optional[Dict[str, Any]] = None,
        evidence_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[np.ndarray], Dict[str, float]]:
        if self.model is None:
            self.load()

        import torch  # type: ignore

        t0 = time.perf_counter()
        if preloaded and "text" in preloaded:
            text = preloaded["text"]
            frontend_warnings = list(preloaded.get("frontend_warnings") or [])
        else:
            text, frontend_warnings = self.preprocess_text_with_warnings(params.text)

        emo_alpha = self.profile.emo_alpha if params.emo_alpha is None else float(params.emo_alpha)
        cfg_rate = self.profile.cfg_rate if params.cfg_rate is None else float(params.cfg_rate)
        repetition_penalty = (
            self.profile.repetition_penalty
            if params.repetition_penalty is None
            else float(params.repetition_penalty)
        )
        num_beams = self.profile.num_beams if params.num_beams is None else int(params.num_beams)
        diffusion_steps = (
            self.profile.diffusion_steps if params.diffusion_steps is None else int(params.diffusion_steps)
        )

        if params.seed is not None:
            torch.manual_seed(int(params.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(params.seed))

        spk_cond_emb, style, prompt_condition, ref_mel = self._get_or_compute_spk_cond(
            params.spk_audio_prompt, preloaded=preloaded
        )
        emo_cond_emb, reused_spk = self._get_or_compute_emo_cond(
            params.spk_audio_prompt,
            params.emo_audio_prompt,
            spk_cond_emb,
            preloaded=preloaded,
        )
        if reused_spk and params.emo_audio_prompt is None:
            emo_alpha = 1.0

        if preloaded and preloaded.get("text_tokens") is not None:
            text_tokens_list = preloaded["text_tokens"]
        elif self.frontend_adapter is not None:
            if preloaded and preloaded.get("frontend_v2_normalized"):
                text_tokens_list = self.frontend_adapter.tokenize_normalized(text)
            else:
                text_tokens_list = self.frontend_adapter.tokenize(text)
        else:
            text_tokens_list = self.model.tokenizer.tokenize(text)

        if self.frontend_adapter is not None:
            segments = V2FrontendAdapter.split_segments_safe(
                text_tokens_list, params.max_text_tokens_per_segment
            )
        else:
            segments = self.model.tokenizer.split_segments(
                text_tokens_list, params.max_text_tokens_per_segment
            )

        if params.injected_codes is not None and len(params.injected_codes) != len(segments):
            raise ValueError(
                f"injected_codes segment count ({len(params.injected_codes)}) does not match "
                f"text segment count ({len(segments)})."
            )

        s2mel_dtype = torch.float16 if self.profile.s2mel_fp16 else None
        gpt_dtype = self.model.dtype
        raw_segments: List[np.ndarray] = []
        seg_code_lens: List[int] = []
        seg_hit_max: List[bool] = []
        seg_code_sha256: List[str] = []
        seg_exported_codes: List[List[int]] = []

        gpt_gen_time = 0.0
        gpt_fwd_time = 0.0
        s2mel_time = 0.0
        bigvgan_time = 0.0

        with torch.no_grad():
            for seg_idx, sent in enumerate(segments):
                token_ids = self.model.tokenizer.convert_tokens_to_ids(sent)
                text_tokens = torch.tensor(token_ids, dtype=torch.int32, device=self.model.device).unsqueeze(0)
                dev_type = text_tokens.device.type

                m0 = time.perf_counter()
                with torch.amp.autocast(dev_type, enabled=gpt_dtype is not None, dtype=gpt_dtype):
                    emovec = self.model.gpt.merge_emovec(
                        spk_cond_emb,
                        emo_cond_emb,
                        torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                        torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                        alpha=emo_alpha,
                    )
                    if params.injected_codes is not None:
                        inj_seq = [int(c) for c in params.injected_codes[seg_idx]]
                        if not inj_seq:
                            raise RuntimeError("Empty mel codes generated (code_len=0)")
                        speech_conditioning_latent = self._get_speech_conditioning_latent(
                            spk_cond_emb,
                            torch.tensor([spk_cond_emb.shape[1]], device=text_tokens.device),
                        )
                        codes = torch.tensor([inj_seq], dtype=torch.long, device=text_tokens.device)
                        code_lens = torch.tensor([len(inj_seq)], dtype=torch.long, device=text_tokens.device)
                        hit_max_flags = [False]
                    else:
                        codes, speech_conditioning_latent = self.model.gpt.inference_speech(
                            spk_cond_emb,
                            text_tokens,
                            emo_cond_emb,
                            cond_lengths=torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                            emo_cond_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                            emo_vec=emovec,
                            do_sample=bool(params.do_sample),
                            top_p=params.top_p,
                            top_k=params.top_k,
                            temperature=params.temperature,
                            num_return_sequences=1,
                            length_penalty=params.length_penalty,
                            num_beams=num_beams,
                            repetition_penalty=repetition_penalty,
                            max_generate_length=params.max_mel_tokens,
                        )
                        codes, code_lens, hit_max_flags = extract_code_lengths(
                            codes, self.model.stop_mel_token, return_hit_max=True
                        )
                gpt_gen_time += time.perf_counter() - m0

                code_len_i = int(code_lens[0].item())
                hit_max_i = bool(hit_max_flags[0])
                seg_code_lens.append(code_len_i)
                seg_hit_max.append(hit_max_i)
                valid_codes_i = [int(c) for c in codes[0, :code_len_i].detach().cpu().tolist()]
                seg_code_sha256.append(_compute_code_sha256(valid_codes_i))
                if params.export_codes:
                    seg_exported_codes.append(valid_codes_i)
                if hit_max_i:
                    logger.warning(
                        "Segment %d hit max_mel_tokens=%d (code_len=%d, stop_mel_token not emitted).",
                        seg_idx,
                        int(params.max_mel_tokens),
                        code_len_i,
                    )

                m1 = time.perf_counter()
                use_speed = torch.zeros(spk_cond_emb.size(0), device=spk_cond_emb.device, dtype=torch.long)
                with torch.amp.autocast(dev_type, enabled=gpt_dtype is not None, dtype=gpt_dtype):
                    latent = self.model.gpt(
                        speech_conditioning_latent,
                        text_tokens,
                        torch.tensor([text_tokens.shape[-1]], device=text_tokens.device),
                        codes,
                        torch.tensor([codes.shape[-1]], device=text_tokens.device),
                        emo_cond_emb,
                        cond_mel_lengths=torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_cond_mel_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_vec=emovec,
                        use_speed=use_speed,
                    )
                gpt_fwd_time += time.perf_counter() - m1

                m2 = time.perf_counter()
                with torch.amp.autocast(dev_type, enabled=s2mel_dtype is not None, dtype=s2mel_dtype):
                    latent = self.model.s2mel.models["gpt_layer"](latent)
                    max_valid_code = max(0, int(self.model.stop_mel_token) - 2)
                    safe_codes = codes.clamp(min=0, max=max_valid_code)
                    # ResidualVQ.vq2emb expects [num_quantizers, B, T] (see residual_vq.py:151 vq[idx]).
                    s_infer = self.model.semantic_codec.quantizer.vq2emb(safe_codes.unsqueeze(0))
                    if int(s_infer.shape[0]) != int(safe_codes.shape[0]):
                        raise RuntimeError(
                            f"vq2emb batch mismatch: expected B={int(safe_codes.shape[0])}, got {tuple(s_infer.shape)}"
                        )
                    s_infer = s_infer.transpose(1, 2) + latent
                    target_lengths = (code_lens.float() * 1.72).long()
                    cond = self.model.s2mel.models["length_regulator"](
                        s_infer, ylens=target_lengths, n_quantizers=3, f0=None
                    )[0]
                    cat_condition = torch.cat([prompt_condition, cond], dim=1)
                    cfm = self.model.s2mel.models["cfm"]
                    if hasattr(cfm, "estimator") and cfm.estimator is not None:
                        in_channels = int(getattr(cfm, "in_channels", ref_mel.size(1)))
                        total_t = int(cat_condition.size(1))
                        x_lens_single = torch.LongTensor([total_t]).to(cond.device)
                        prompt_lens_single = torch.LongTensor([ref_mel.size(-1)]).to(cond.device)
                        seg_seed = None if params.seed is None else int(params.seed) + int(seg_idx)
                        z = _generate_cfm_noise(
                            in_channels=in_channels,
                            x_lens=x_lens_single,
                            total_t=total_t,
                            device=cat_condition.device,
                            seeds=[seg_seed],
                        )
                        t_span = torch.linspace(0, 1, diffusion_steps + 1, device=cat_condition.device)
                        vc_target = cfm_solve_euler_batched(
                            estimator_fn=cfm.estimator,
                            x=z,
                            x_lens=x_lens_single,
                            prompt=ref_mel,
                            mu=cat_condition,
                            style=style,
                            t_span=t_span,
                            inference_cfg_rate=cfg_rate,
                            zero_prompt_speech_token=bool(getattr(cfm, "zero_prompt_speech_token", False)),
                            prompt_lens=prompt_lens_single,
                        )
                    else:
                        vc_target = cfm.inference(
                            cat_condition,
                            torch.LongTensor([cat_condition.size(1)]).to(cond.device),
                            ref_mel,
                            style,
                            None,
                            diffusion_steps,
                            inference_cfg_rate=cfg_rate,
                        )
                    vc_target = vc_target[:, :, ref_mel.size(-1) :]
                s2mel_time += time.perf_counter() - m2

                m3 = time.perf_counter()
                wav = self.model.bigvgan(vc_target.float()).squeeze()
                bigvgan_time += time.perf_counter() - m3
                raw_segments.append(_to_1d_float32_numpy(wav))

        if evidence_out is not None:
            repro_level = (
                "strict_single"
                if (bool(params.strict_deterministic) or params.seed is not None)
                else "batch_best_effort"
            )
            ev_payload: Dict[str, Any] = {
                "batch_size": 1,
                "batch_index": 0,
                "batch_seed": params.seed,
                "strict_deterministic": bool(params.strict_deterministic),
                "reproducibility_level": repro_level,
                "code_len": int(sum(seg_code_lens)),
                "segment_code_lens": list(seg_code_lens),
                "code_sha256": _combine_code_sha256(seg_code_sha256),
                "segment_code_sha256": list(seg_code_sha256),
                "used_injected_codes": bool(params.injected_codes is not None),
                "hit_max_mel_tokens": bool(any(seg_hit_max)),
                "frontend_warnings": list(frontend_warnings),
            }
            if params.export_codes:
                ev_payload["exported_codes"] = [list(c) for c in seg_exported_codes]
            evidence_out.update(ev_payload)

        timings = {
            "gpt_gen_s": gpt_gen_time,
            "gpt_fwd_s": gpt_fwd_time,
            "s2mel_s": s2mel_time,
            "bigvgan_s": bigvgan_time,
            "gpu_total_s": time.perf_counter() - t0,
        }
        return raw_segments, timings

    def synthesize(
        self,
        params: SynthesisParams,
        preloaded: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        """End-to-end synthesis returning in-memory WAV bytes and ``pre_pcm_peak_limit_v2`` evidence."""
        extra_evidence: Dict[str, Any] = {}
        raw_segments, timings = self.synthesize_raw_segments(
            params, preloaded=preloaded, evidence_out=extra_evidence
        )
        t_enc = time.perf_counter()
        pcm16, save_evidence = apply_pre_pcm_peak_limit_v2(
            raw_segments,
            sampling_rate=DEFAULT_SAMPLING_RATE,
            interval_silence_ms=params.interval_silence_ms,
        )
        save_evidence["infer_v2_sha256"] = self.infer_v2_sha256
        save_evidence.update(extra_evidence)
        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=DEFAULT_SAMPLING_RATE)
        timings["encode_s"] = time.perf_counter() - t_enc

        if params.output_path:
            out_path = Path(params.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)

        duration = pcm16.shape[0] / float(DEFAULT_SAMPLING_RATE)
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sampling_rate=DEFAULT_SAMPLING_RATE,
            duration=duration,
            seed=params.seed,
            save_evidence=save_evidence,
            timings=timings,
        )

    @staticmethod
    def _unpack_batch_item(
        item: Union[SynthesisParams, Tuple[SynthesisParams, Optional[Dict[str, Any]]]]
    ) -> Tuple[SynthesisParams, Optional[Dict[str, Any]]]:
        if isinstance(item, tuple):
            return item[0], item[1]
        return item, None

    def _run_gpt_latent_forward_batched(
        self,
        speech_conditioning_latent: Any,
        text_tokens: Any,
        text_lengths: Any,
        codes: Any,
        code_lens: Any,
        emo_cond_emb: Any,
        spk_cond_lengths: Any,
        emo_cond_lengths: Any,
        emovec: Any,
        use_speed: Any,
    ) -> Any:
        """Run GPT secondary latent forward with exact padding isolation for B > 1.

        Upstream ``UnifiedVoice.get_logits`` calls ``self.gpt(inputs_embeds=emb)``
        without an ``attention_mask``. When ``text_lengths`` vary across the batch,
        we pass an explicit ``attention_mask`` masking out the extra right-padded
        ``stop_text_token`` entries so causal attention for ``mel_emb`` is
        mathematically identical to ``B == 1``.
        """
        import torch
        import torch.nn.functional as F

        bsz = int(text_tokens.shape[0])
        gpt = self.model.gpt

        # Equal text lengths have zero extra stop_text_token padding -> upstream forward is exact.
        if bsz == 1 or int(text_lengths.min().item()) == int(text_lengths.max().item()):
            return gpt(
                speech_conditioning_latent,
                text_tokens,
                text_lengths,
                codes,
                code_lens,
                emo_cond_emb,
                cond_mel_lengths=spk_cond_lengths,
                emo_cond_mel_lengths=emo_cond_lengths,
                emo_vec=emovec,
                use_speed=use_speed,
            )

        required_attrs = (
            "gpt",
            "text_embedding",
            "text_pos_embedding",
            "mel_embedding",
            "mel_pos_embedding",
            "final_norm",
            "set_text_padding",
            "set_mel_padding",
            "build_aligned_inputs_and_targets",
        )
        if all(hasattr(gpt, attr) for attr in required_attrs):
            text_in = gpt.set_text_padding(text_tokens.clone(), text_lengths)
            text_in = F.pad(text_in, (0, 1), value=gpt.stop_text_token)

            mel_in = gpt.set_mel_padding(codes.clone(), code_lens)
            mel_in = F.pad(mel_in, (0, 1), value=gpt.stop_mel_token)

            if getattr(gpt, "spk_cond_mode", "conformer") == "campplus":
                zeros = torch.zeros(
                    speech_conditioning_latent.size(0),
                    2,
                    speech_conditioning_latent.size(2),
                    dtype=speech_conditioning_latent.dtype,
                    device=speech_conditioning_latent.device,
                )
                conds = torch.cat((speech_conditioning_latent + emovec.unsqueeze(1), zeros), dim=1)
            else:
                duration_emb = gpt.speed_emb(torch.zeros_like(use_speed))
                duration_emb_half = gpt.speed_emb(torch.ones_like(use_speed))
                conds = torch.cat(
                    (
                        speech_conditioning_latent + emovec.unsqueeze(1),
                        duration_emb_half.unsqueeze(1),
                        duration_emb.unsqueeze(1),
                    ),
                    dim=1,
                )

            text_in, _ = gpt.build_aligned_inputs_and_targets(text_in, gpt.start_text_token, gpt.stop_text_token)
            text_emb = gpt.text_embedding(text_in) + gpt.text_pos_embedding(text_in)

            mel_in, _ = gpt.build_aligned_inputs_and_targets(mel_in, gpt.start_mel_token, gpt.stop_mel_token)
            mel_emb = gpt.mel_embedding(mel_in) + gpt.mel_pos_embedding(mel_in)

            emb = torch.cat([conds, text_emb, mel_emb], dim=1)
            attn_mask = build_gpt_latent_attention_mask(
                cond_len=int(conds.shape[1]),
                text_lengths=text_lengths,
                max_text_len=int(text_tokens.shape[1]),
                mel_seq_len=int(mel_emb.shape[1]),
            )
            gpt_out = gpt.gpt(inputs_embeds=emb, attention_mask=attn_mask, return_dict=True)
            offset = int(conds.shape[1])
            enc = gpt.final_norm(gpt_out.last_hidden_state[:, offset:])
            mel_latent = enc[:, -mel_emb.shape[1] :]
            return mel_latent[:, :-2]

        # Safe fallback for simplified/custom GPT wrappers without internal `.gpt`
        max_code_len = int(codes.shape[1])
        latents: List[Any] = []
        for i in range(bsz):
            t_len_i = int(text_lengths[i].item())
            c_len_i = int(code_lens[i].item())
            if c_len_i <= 0:
                raise RuntimeError("Empty mel codes generated (code_len=0)")
            lat_i = gpt(
                speech_conditioning_latent[i : i + 1],
                text_tokens[i : i + 1, :t_len_i],
                text_lengths[i : i + 1],
                codes[i : i + 1, :c_len_i],
                torch.tensor([c_len_i], dtype=torch.long, device=codes.device),
                emo_cond_emb[i : i + 1, : int(emo_cond_lengths[i].item())],
                cond_mel_lengths=spk_cond_lengths[i : i + 1],
                emo_cond_mel_lengths=emo_cond_lengths[i : i + 1],
                emo_vec=emovec[i : i + 1],
                use_speed=use_speed[i : i + 1],
            )
            if lat_i.shape[1] < max_code_len:
                pad_len = max_code_len - int(lat_i.shape[1])
                lat_i = F.pad(lat_i, (0, 0, 0, pad_len), value=0.0)
            latents.append(lat_i[:, :max_code_len, :])
        return torch.cat(latents, dim=0)

    def synthesize_raw_segments_batch(
        self,
        prepared_batch: Sequence[Union[SynthesisParams, Tuple[SynthesisParams, Optional[Dict[str, Any]]]]],
        max_batch_size: Optional[int] = None,
        evidences_out: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[List[np.ndarray], Dict[str, float]]]:
        """Run micro-batched GPU synthesis for ``B >= 1`` utterances.

        - ``B == 1`` or ``strict_deterministic=True`` delegates directly to
          ``synthesize_raw_segments`` (strict ``B=1`` isolation).
        - ``B > 1`` slices every compatible segment group to ``<= max_seg_batch``
          (default ``self.profile.micro_batch_size``) so multi-segment long lines
          never blow up VRAM beyond the configured micro-batch cap, then batches:
            1. GPT conditioning + ``merge_emovec`` (with true ``cond_lengths`` along ``dim=1``)
            2. GPT autoregressive ``inference_speech`` (left-padded via ``prepare_gpt_inputs``)
            3. GPT secondary latent forward (exact ``attention_mask`` over right-padded text)
            4. S2Mel CFM Euler ODE solver (per-sample ``torch.Generator`` noise + ``prompt_lens``)
          While keeping ``length_regulator`` and ``BigVGAN`` strictly per-sample.
        """
        try:
            return self._synthesize_raw_segments_batch_impl(
                prepared_batch=prepared_batch,
                max_batch_size=max_batch_size,
                evidences_out=evidences_out,
            )
        except SuccessTTSOOMError:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                raise SuccessTTSOOMError(f"GPU out of memory during batched synthesis: {exc}") from exc
            raise

    def _synthesize_raw_segments_batch_impl(
        self,
        prepared_batch: Sequence[Union[SynthesisParams, Tuple[SynthesisParams, Optional[Dict[str, Any]]]]],
        max_batch_size: Optional[int] = None,
        evidences_out: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[List[np.ndarray], Dict[str, float]]]:
        if not prepared_batch:
            if evidences_out is not None:
                evidences_out.clear()
            return []
        if len(prepared_batch) == 1:
            params0, preloaded0 = self._unpack_batch_item(prepared_batch[0])
            ev0: Dict[str, Any] = {}
            res0 = self.synthesize_raw_segments(params0, preloaded=preloaded0, evidence_out=ev0)
            if evidences_out is not None:
                evidences_out.clear()
                evidences_out.append(ev0)
            return [res0]

        # Enforce strict_deterministic=True items to run strictly as B=1
        unpacked = [self._unpack_batch_item(item) for item in prepared_batch]
        if any(bool(p.strict_deterministic) for p, _ in unpacked):
            num_all = len(unpacked)
            merged_results: List[Optional[Tuple[List[np.ndarray], Dict[str, float]]]] = [None] * num_all
            merged_evidences: List[Dict[str, Any]] = [{} for _ in range(num_all)]
            normal_indices: List[int] = []

            for idx, (params, preloaded) in enumerate(unpacked):
                if params.strict_deterministic:
                    ev_i: Dict[str, Any] = {}
                    merged_results[idx] = self.synthesize_raw_segments(
                        params, preloaded=preloaded, evidence_out=ev_i
                    )
                    merged_evidences[idx] = ev_i
                else:
                    normal_indices.append(idx)

            if len(normal_indices) == 1:
                idx = normal_indices[0]
                params, preloaded = unpacked[idx]
                ev_i = {}
                merged_results[idx] = self.synthesize_raw_segments(
                    params, preloaded=preloaded, evidence_out=ev_i
                )
                merged_evidences[idx] = ev_i
            elif len(normal_indices) > 1:
                normal_batch = [prepared_batch[i] for i in normal_indices]
                normal_evs: List[Dict[str, Any]] = []
                normal_res = self.synthesize_raw_segments_batch(
                    normal_batch, max_batch_size=max_batch_size, evidences_out=normal_evs
                )
                for idx, res_i, ev_i in zip(normal_indices, normal_res, normal_evs):
                    merged_results[idx] = res_i
                    merged_evidences[idx] = ev_i

            if evidences_out is not None:
                evidences_out.clear()
                evidences_out.extend(merged_evidences)
            final_merged: List[Tuple[List[np.ndarray], Dict[str, float]]] = []
            for idx, r in enumerate(merged_results):
                if r is None:
                    raise RuntimeError(
                        f"Strict-deterministic batch merge missing result at index {idx} (expected {num_all})."
                    )
                final_merged.append(r)
            return final_merged

        if self.model is None:
            self.load()

        import torch

        t0 = time.perf_counter()
        num_utts = len(prepared_batch)
        max_seg_batch = max(
            1, int(max_batch_size if max_batch_size is not None else self.profile.micro_batch_size)
        )
        s2mel_dtype = torch.float16 if self.profile.s2mel_fp16 else None
        gpt_dtype = self.model.dtype
        stop_text_token = int(getattr(self.model.gpt, "stop_text_token", 1))

        # 1. Per-utterance conditioning lookup (LRU cache) and text segmentation
        utt_segment_counts: List[int] = [0] * num_utts
        utt_outputs: List[List[Optional[np.ndarray]]] = []
        utt_seg_code_lens: List[List[int]] = []
        utt_seg_hit_max: List[List[bool]] = []
        utt_seg_code_sha256: List[List[str]] = []
        utt_seg_exported_codes: List[List[List[int]]] = []
        utt_seg_batches: List[List[Dict[str, Any]]] = []
        utt_frontend_warnings: List[List[str]] = []
        utt_batch_meta: List[Dict[str, Any]] = [
            {"batch_size": 1, "batch_index": 0, "batch_seed": None, "batch_member_indices": [idx]}
            for idx in range(num_utts)
        ]
        seg_items: List[Dict[str, Any]] = []

        for utt_idx, (params, preloaded) in enumerate(unpacked):
            if preloaded and "text" in preloaded:
                text = preloaded["text"]
                frontend_warnings = list(preloaded.get("frontend_warnings") or [])
            else:
                text, frontend_warnings = self.preprocess_text_with_warnings(params.text)
            utt_frontend_warnings.append(frontend_warnings)

            emo_alpha = self.profile.emo_alpha if params.emo_alpha is None else float(params.emo_alpha)
            cfg_rate = self.profile.cfg_rate if params.cfg_rate is None else float(params.cfg_rate)
            repetition_penalty = (
                self.profile.repetition_penalty
                if params.repetition_penalty is None
                else float(params.repetition_penalty)
            )
            num_beams = self.profile.num_beams if params.num_beams is None else int(params.num_beams)
            diffusion_steps = (
                self.profile.diffusion_steps if params.diffusion_steps is None else int(params.diffusion_steps)
            )

            spk_cond_emb, style, prompt_condition, ref_mel = self._get_or_compute_spk_cond(
                params.spk_audio_prompt, preloaded=preloaded
            )
            emo_cond_emb, reused_spk = self._get_or_compute_emo_cond(
                params.spk_audio_prompt,
                params.emo_audio_prompt,
                spk_cond_emb,
                preloaded=preloaded,
            )
            if reused_spk and params.emo_audio_prompt is None:
                emo_alpha = 1.0

            if preloaded and preloaded.get("text_tokens") is not None:
                text_tokens_list = preloaded["text_tokens"]
            elif self.frontend_adapter is not None:
                if preloaded and preloaded.get("frontend_v2_normalized"):
                    text_tokens_list = self.frontend_adapter.tokenize_normalized(text)
                else:
                    text_tokens_list = self.frontend_adapter.tokenize(text)
            else:
                text_tokens_list = self.model.tokenizer.tokenize(text)

            if self.frontend_adapter is not None:
                segments = V2FrontendAdapter.split_segments_safe(
                    text_tokens_list, params.max_text_tokens_per_segment
                )
            else:
                segments = self.model.tokenizer.split_segments(
                    text_tokens_list, params.max_text_tokens_per_segment
                )

            if params.injected_codes is not None and len(params.injected_codes) != len(segments):
                raise ValueError(
                    f"Utterance {utt_idx} injected_codes segment count ({len(params.injected_codes)}) "
                    f"does not match text segment count ({len(segments)})."
                )

            utt_segment_counts[utt_idx] = len(segments)
            utt_outputs.append([None] * len(segments))
            utt_seg_code_lens.append([0] * len(segments))
            utt_seg_hit_max.append([False] * len(segments))
            utt_seg_code_sha256.append([""] * len(segments))
            utt_seg_exported_codes.append([[] for _ in range(len(segments))])
            utt_seg_batches.append([{} for _ in range(len(segments))])

            compat_key = (
                num_beams,
                bool(params.do_sample),
                float(params.top_p),
                int(params.top_k),
                float(params.temperature),
                float(params.length_penalty),
                float(repetition_penalty),
                int(params.max_mel_tokens),
                float(cfg_rate),
                int(diffusion_steps),
                bool(params.injected_codes is not None),
            )
            for seg_idx, sent in enumerate(segments):
                token_ids = self.model.tokenizer.convert_tokens_to_ids(sent)
                seg_items.append(
                    {
                        "utt_idx": utt_idx,
                        "seg_idx": seg_idx,
                        "seed": params.seed,
                        "token_ids": token_ids,
                        "spk_cond_emb": spk_cond_emb,
                        "emo_cond_emb": emo_cond_emb,
                        "style": style,
                        "prompt_condition": prompt_condition,
                        "ref_mel": ref_mel,
                        "emo_alpha": emo_alpha,
                        "cfg_rate": cfg_rate,
                        "repetition_penalty": repetition_penalty,
                        "num_beams": num_beams,
                        "diffusion_steps": diffusion_steps,
                        "do_sample": bool(params.do_sample),
                        "top_p": float(params.top_p),
                        "top_k": int(params.top_k),
                        "temperature": float(params.temperature),
                        "length_penalty": float(params.length_penalty),
                        "max_mel_tokens": int(params.max_mel_tokens),
                        "injected_codes": (
                            [int(c) for c in params.injected_codes[seg_idx]]
                            if params.injected_codes is not None
                            else None
                        ),
                        "export_codes": bool(params.export_codes),
                        "compat_key": compat_key,
                    }
                )

        # Group flattened segments by identical decoding hyperparameters, then chunk each group
        # strictly to <= max_seg_batch to prevent multi-segment long utterances from OOMing VRAM.
        compat_groups: List[List[Dict[str, Any]]] = []
        group_map: Dict[Any, int] = {}
        for seg_item in seg_items:
            key = seg_item["compat_key"]
            if key not in group_map:
                group_map[key] = len(compat_groups)
                compat_groups.append([])
            compat_groups[group_map[key]].append(seg_item)

        sub_batches: List[List[Dict[str, Any]]] = []
        for group in compat_groups:
            for start in range(0, len(group), max_seg_batch):
                sub_batches.append(group[start : start + max_seg_batch])

        gpt_gen_time = 0.0
        gpt_fwd_time = 0.0
        s2mel_time = 0.0
        bigvgan_time = 0.0

        with torch.no_grad():
            for group in sub_batches:
                bsz = len(group)
                device = self.model.device
                dev_type = torch.device(device).type

                batch_seed: Optional[int] = None
                for item in group:
                    if item["seed"] is not None:
                        batch_seed = int(item["seed"])
                        break
                if batch_seed is not None:
                    torch.manual_seed(batch_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(batch_seed)

                token_tensors = [
                    torch.tensor(item["token_ids"], dtype=torch.int32, device=device) for item in group
                ]
                text_tokens_padded, text_lengths = pad_text_tokens(token_tensors, pad_token_id=stop_text_token)
                spk_cond_padded, spk_cond_lengths = pad_cond_embeddings([item["spk_cond_emb"] for item in group])
                emo_cond_padded, emo_cond_lengths = pad_cond_embeddings([item["emo_cond_emb"] for item in group])

                alphas = [item["emo_alpha"] for item in group]
                if len(set(alphas)) == 1:
                    alpha_arg: Any = float(alphas[0])
                else:
                    alpha_arg = torch.tensor(
                        alphas, dtype=spk_cond_padded.dtype, device=device
                    ).unsqueeze(-1)

                cfg_rate = group[0]["cfg_rate"]
                repetition_penalty = group[0]["repetition_penalty"]
                num_beams = group[0]["num_beams"]
                diffusion_steps = group[0]["diffusion_steps"]
                do_sample = bool(group[0]["do_sample"])

                # Stage A: Batched GPT merge_emovec + autoregressive inference_speech (or injected codes)
                m0 = time.perf_counter()
                with torch.amp.autocast(dev_type, enabled=gpt_dtype is not None, dtype=gpt_dtype):
                    emovec = self.model.gpt.merge_emovec(
                        spk_cond_padded,
                        emo_cond_padded,
                        spk_cond_lengths,
                        emo_cond_lengths,
                        alpha=alpha_arg,
                    )
                    if group[0]["injected_codes"] is not None:
                        inj_lists = [item["injected_codes"] for item in group]
                        if any(not seq for seq in inj_lists):
                            raise RuntimeError("Empty mel codes generated (code_len=0)")
                        speech_conditioning_latent = self._get_speech_conditioning_latent(
                            spk_cond_padded, spk_cond_lengths
                        )
                        max_inj_len = max(len(seq) for seq in inj_lists)
                        codes = torch.full(
                            (bsz, max_inj_len),
                            int(self.model.stop_mel_token),
                            dtype=torch.long,
                            device=device,
                        )
                        code_lens_list: List[int] = []
                        for i, seq in enumerate(inj_lists):
                            codes[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                            code_lens_list.append(len(seq))
                        code_lens = torch.tensor(code_lens_list, dtype=torch.long, device=device)
                        hit_max_flags = [False] * bsz
                    else:
                        codes, speech_conditioning_latent = self.model.gpt.inference_speech(
                            spk_cond_padded,
                            text_tokens_padded,
                            emo_cond_padded,
                            cond_lengths=spk_cond_lengths,
                            emo_cond_lengths=emo_cond_lengths,
                            emo_vec=emovec,
                            do_sample=do_sample,
                            top_p=group[0]["top_p"],
                            top_k=group[0]["top_k"],
                            temperature=group[0]["temperature"],
                            num_return_sequences=1,
                            length_penalty=group[0]["length_penalty"],
                            num_beams=num_beams,
                            repetition_penalty=repetition_penalty,
                            max_generate_length=group[0]["max_mel_tokens"],
                        )
                        codes, code_lens, hit_max_flags = extract_code_lengths(
                            codes, self.model.stop_mel_token, return_hit_max=True
                        )
                gpt_gen_time += time.perf_counter() - m0

                sub_batch_members = [int(it["utt_idx"]) for it in group]
                for i, item in enumerate(group):
                    u_idx = int(item["utt_idx"])
                    s_idx = int(item["seg_idx"])
                    c_len_i = int(code_lens[i].item())
                    hit_max_i = bool(hit_max_flags[i])
                    utt_seg_code_lens[u_idx][s_idx] = c_len_i
                    utt_seg_hit_max[u_idx][s_idx] = hit_max_i
                    valid_codes_i = [int(c) for c in codes[i, :c_len_i].detach().cpu().tolist()]
                    utt_seg_code_sha256[u_idx][s_idx] = _compute_code_sha256(valid_codes_i)
                    if item["export_codes"]:
                        utt_seg_exported_codes[u_idx][s_idx] = valid_codes_i
                    seg_batch_meta = {
                        "batch_size": int(bsz),
                        "batch_index": int(i),
                        "batch_seed": batch_seed,
                        "batch_member_indices": list(sub_batch_members),
                    }
                    utt_seg_batches[u_idx][s_idx] = seg_batch_meta
                    if s_idx == 0:
                        utt_batch_meta[u_idx] = dict(seg_batch_meta)
                    if hit_max_i:
                        logger.warning(
                            "Utterance %d segment %d hit max_mel_tokens=%d (code_len=%d, stop_mel_token not emitted).",
                            u_idx,
                            s_idx,
                            int(item["max_mel_tokens"]),
                            c_len_i,
                        )

                # Stage B: Batched GPT secondary latent forward (exact masked for variable text_lengths)
                m1 = time.perf_counter()
                use_speed = torch.zeros(bsz, device=spk_cond_padded.device, dtype=torch.long)
                with torch.amp.autocast(dev_type, enabled=gpt_dtype is not None, dtype=gpt_dtype):
                    latent = self._run_gpt_latent_forward_batched(
                        speech_conditioning_latent=speech_conditioning_latent,
                        text_tokens=text_tokens_padded,
                        text_lengths=text_lengths,
                        codes=codes,
                        code_lens=code_lens,
                        emo_cond_emb=emo_cond_padded,
                        spk_cond_lengths=spk_cond_lengths,
                        emo_cond_lengths=emo_cond_lengths,
                        emovec=emovec,
                        use_speed=use_speed,
                    )
                gpt_fwd_time += time.perf_counter() - m1

                # Stage C: Per-sample length_regulator (avoids GroupNorm padding bias) + Batched CFM
                m2 = time.perf_counter()
                with torch.amp.autocast(dev_type, enabled=s2mel_dtype is not None, dtype=s2mel_dtype):
                    latent = self.model.s2mel.models["gpt_layer"](latent)
                    max_valid_code = max(0, int(self.model.stop_mel_token) - 2)
                    safe_codes = codes.clamp(min=0, max=max_valid_code)
                    # ResidualVQ.vq2emb expects [num_quantizers, B, T] (see residual_vq.py:151 vq[idx]).
                    s_infer = self.model.semantic_codec.quantizer.vq2emb(safe_codes.unsqueeze(0))
                    if int(s_infer.shape[0]) != int(safe_codes.shape[0]):
                        raise RuntimeError(
                            f"vq2emb batch mismatch: expected B={int(safe_codes.shape[0])}, got {tuple(s_infer.shape)}"
                        )
                    s_infer = s_infer.transpose(1, 2) + latent
                    target_lengths = (code_lens.float() * 1.72).long()

                    gen_conditions: List[Any] = []
                    for i in range(bsz):
                        c_len_i = int(code_lens[i].item())
                        cond_i = self.model.s2mel.models["length_regulator"](
                            s_infer[i : i + 1, :c_len_i, :],
                            ylens=target_lengths[i : i + 1],
                            n_quantizers=3,
                            f0=None,
                        )[0]
                        gen_conditions.append(cond_i)

                    prompt_conditions = [item["prompt_condition"] for item in group]
                    ref_mels = [item["ref_mel"] for item in group]
                    styles = [item["style"] for item in group]

                    cat_condition, x_lens, prompt_lens = pad_cat_conditions(prompt_conditions, gen_conditions)
                    ref_mel_padded, _ = pad_ref_mels(ref_mels)
                    style_batched = torch.cat(styles, dim=0)

                    cfm = self.model.s2mel.models["cfm"]
                    if hasattr(cfm, "estimator") and cfm.estimator is not None:
                        in_channels = int(getattr(cfm, "in_channels", ref_mel_padded.size(1)))
                        total_t = int(cat_condition.size(1))
                        per_item_seeds = [
                            None if item["seed"] is None else int(item["seed"]) + int(item["seg_idx"])
                            for item in group
                        ]
                        z = _generate_cfm_noise(
                            in_channels=in_channels,
                            x_lens=x_lens,
                            total_t=total_t,
                            device=cat_condition.device,
                            seeds=per_item_seeds,
                        )
                        t_span = torch.linspace(0, 1, diffusion_steps + 1, device=cat_condition.device)
                        vc_target = cfm_solve_euler_batched(
                            estimator_fn=cfm.estimator,
                            x=z,
                            x_lens=x_lens,
                            prompt=ref_mel_padded,
                            mu=cat_condition,
                            style=style_batched,
                            t_span=t_span,
                            inference_cfg_rate=cfg_rate,
                            zero_prompt_speech_token=bool(getattr(cfm, "zero_prompt_speech_token", False)),
                            prompt_lens=prompt_lens,
                        )
                        vc_slices = [
                            vc_target[i : i + 1, :, int(prompt_lens[i].item()) : int(x_lens[i].item())]
                            for i in range(bsz)
                        ]
                    else:
                        vc_slices = []
                        for i in range(bsz):
                            cat_i = torch.cat([prompt_conditions[i], gen_conditions[i]], dim=1)
                            vc_i = cfm.inference(
                                cat_i,
                                torch.LongTensor([cat_i.size(1)]).to(cat_i.device),
                                ref_mels[i],
                                styles[i],
                                None,
                                diffusion_steps,
                                inference_cfg_rate=cfg_rate,
                            )
                            vc_slices.append(vc_i[:, :, ref_mels[i].size(-1) :])
                s2mel_time += time.perf_counter() - m2

                # Stage D: Per-sample BigVGAN (zero receptive-field boundary crosstalk)
                m3 = time.perf_counter()
                for i, item in enumerate(group):
                    wav = self.model.bigvgan(vc_slices[i].float()).squeeze()
                    utt_outputs[item["utt_idx"]][item["seg_idx"]] = _to_1d_float32_numpy(wav)
                bigvgan_time += time.perf_counter() - m3

        total_gpu_s = time.perf_counter() - t0
        per_utt_timings = {
            "gpt_gen_s": gpt_gen_time / num_utts,
            "gpt_fwd_s": gpt_fwd_time / num_utts,
            "s2mel_s": s2mel_time / num_utts,
            "bigvgan_s": bigvgan_time / num_utts,
            "gpu_total_s": total_gpu_s / num_utts,
            "batch_gpu_total_s": total_gpu_s,
            "micro_batch_size": float(num_utts),
        }

        if evidences_out is not None:
            evidences_out.clear()
        results: List[Tuple[List[np.ndarray], Dict[str, float]]] = []
        for utt_idx in range(num_utts):
            raw_segs = utt_outputs[utt_idx]
            if any(seg is None for seg in raw_segs):
                missing_idx = [i for i, seg in enumerate(raw_segs) if seg is None]
                raise RuntimeError(
                    f"Utterance {utt_idx} missing synthesized segments {missing_idx} (expected {len(raw_segs)})."
                )
            segs = [seg for seg in raw_segs if seg is not None]
            results.append((segs, dict(per_utt_timings)))
            if evidences_out is not None:
                meta = utt_batch_meta[utt_idx]
                utt_params = unpacked[utt_idx][0]
                repro_level = (
                    "batch_best_effort"
                    if int(meta["batch_size"]) > 1
                    else ("strict_single" if utt_params.seed is not None else "batch_best_effort")
                )
                ev_item: Dict[str, Any] = {
                    "batch_size": int(meta["batch_size"]),
                    "batch_index": int(meta["batch_index"]),
                    "batch_seed": meta["batch_seed"],
                    "batch_member_indices": list(meta.get("batch_member_indices", [utt_idx])),
                    "segment_batches": [dict(sb) for sb in utt_seg_batches[utt_idx]],
                    "strict_deterministic": False,
                    "reproducibility_level": repro_level,
                    "code_len": int(sum(utt_seg_code_lens[utt_idx])),
                    "segment_code_lens": list(utt_seg_code_lens[utt_idx]),
                    "code_sha256": _combine_code_sha256(utt_seg_code_sha256[utt_idx]),
                    "segment_code_sha256": list(utt_seg_code_sha256[utt_idx]),
                    "used_injected_codes": bool(utt_params.injected_codes is not None),
                    "hit_max_mel_tokens": bool(any(utt_seg_hit_max[utt_idx])),
                    "frontend_warnings": list(utt_frontend_warnings[utt_idx]),
                }
                if utt_params.export_codes:
                    ev_item["exported_codes"] = [list(c) for c in utt_seg_exported_codes[utt_idx]]
                evidences_out.append(ev_item)
        return results

    def synthesize_batch(
        self,
        prepared_batch: Sequence[Union[SynthesisParams, Tuple[SynthesisParams, Optional[Dict[str, Any]]]]],
        max_batch_size: Optional[int] = None,
    ) -> List[SynthesisResult]:
        """End-to-end micro-batched synthesis returning ``List[SynthesisResult]`` in input order."""
        if not prepared_batch:
            return []
        if len(prepared_batch) == 1:
            params0, preloaded0 = self._unpack_batch_item(prepared_batch[0])
            return [self.synthesize(params0, preloaded=preloaded0)]

        extra_evidences: List[Dict[str, Any]] = []
        raw_results = self.synthesize_raw_segments_batch(
            prepared_batch, max_batch_size=max_batch_size, evidences_out=extra_evidences
        )
        final_results: List[SynthesisResult] = []

        for idx, (raw_item, (raw_segments, timings)) in enumerate(zip(prepared_batch, raw_results)):
            params, _ = self._unpack_batch_item(raw_item)
            t_enc = time.perf_counter()
            pcm16, save_evidence = apply_pre_pcm_peak_limit_v2(
                raw_segments,
                sampling_rate=DEFAULT_SAMPLING_RATE,
                interval_silence_ms=params.interval_silence_ms,
            )
            save_evidence["infer_v2_sha256"] = self.infer_v2_sha256
            if idx < len(extra_evidences):
                save_evidence.update(extra_evidences[idx])
            wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=DEFAULT_SAMPLING_RATE)
            timings["encode_s"] = time.perf_counter() - t_enc

            if params.output_path:
                out_path = Path(params.output_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(wav_bytes)

            duration = pcm16.shape[0] / float(DEFAULT_SAMPLING_RATE)
            final_results.append(
                SynthesisResult(
                    wav_bytes=wav_bytes,
                    sampling_rate=DEFAULT_SAMPLING_RATE,
                    duration=duration,
                    seed=params.seed,
                    save_evidence=save_evidence,
                    timings=timings,
                )
            )
        return final_results
