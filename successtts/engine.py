"""Core IndexTTS 2.0 derivative engine wrapper with caching, CFM hoisting, and peak limiting."""

from __future__ import annotations

import hashlib
import io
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


def patch_cfm_solve_euler(cfm_module: Any) -> bool:
    """Patch IndexTTS2 CFM ``solve_euler`` to hoist loop-invariant CFG tensors outside the Euler loop.

    Returns:
        True if patched successfully, False if ``cfm_module`` lacks ``solve_euler``.
    """
    if cfm_module is None or not hasattr(cfm_module, "solve_euler"):
        return False
    if getattr(cfm_module, "_successtts_euler_patched", False):
        return True

    def _optimized_solve_euler(self, x, x_lens, prompt, mu, style, f0, t_span, inference_cfg_rate=0.5):
        import torch

        t = t_span[0]
        prompt_len = prompt.size(-1)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
        x[..., :prompt_len] = 0
        if getattr(self, "zero_prompt_speech_token", False):
            mu = mu.clone()
            mu[..., :prompt_len] = 0

        use_cfg = inference_cfg_rate > 0
        if use_cfg:
            # Hoist loop-invariant CFG concatenated tensors outside the diffusion loop
            stacked_prompt_x = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
            stacked_style = torch.cat([style, torch.zeros_like(style)], dim=0)
            stacked_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)

        num_steps = len(t_span)
        for step in range(1, num_steps):
            dt = t_span[step] - t_span[step - 1]
            if use_cfg:
                stacked_x = torch.cat([x, x], dim=0)
                t_1d = t.unsqueeze(0)
                stacked_t = torch.cat([t_1d, t_1d], dim=0)
                stacked_dphi_dt = self.estimator(
                    stacked_x, stacked_prompt_x, x_lens, stacked_t, stacked_style, stacked_mu
                )
                dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
                dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
            else:
                dphi_dt = self.estimator(x, prompt_x, x_lens, t.unsqueeze(0), style, mu)

            x = x + dt * dphi_dt
            t = t + dt
            x[:, :, :prompt_len] = 0

        return x

    cfm_module.solve_euler = types.MethodType(_optimized_solve_euler, cfm_module)
    cfm_module._successtts_euler_patched = True
    return True


def _canonical_audio_key(path: str) -> str:
    """Stable cache key for a reference audio path."""
    try:
        resolved = os.path.realpath(path)
    except OSError:
        resolved = path
    return resolved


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
    top_p: float = 0.8
    top_k: int = 30
    temperature: float = 0.8
    length_penalty: float = 0.0
    max_mel_tokens: int = 1500
    max_text_tokens_per_segment: int = 120
    interval_silence_ms: int = 200
    output_path: Optional[str] = None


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

        self.frontend_v2: bool = bool(frontend_v2 or frontend_adapter is not None)
        self.glossary_path: Optional[Path] = (
            resolve_glossary_path(glossary_path)
            if self.frontend_v2 or glossary_path is not None
            else None
        )
        if pinyin_vocab_path is not None:
            self.pinyin_vocab_path: Path = Path(pinyin_vocab_path)
        elif self.model_dir is not None and (self.model_dir / "pinyin.vocab").is_file():
            self.pinyin_vocab_path = self.model_dir / "pinyin.vocab"
        else:
            self.pinyin_vocab_path = Path(DEFAULT_PINYIN_VOCAB_PATH)

        if frontend_adapter is not None:
            self.frontend_adapter: Optional[V2FrontendAdapter] = frontend_adapter
            if self.frontend_adapter.glossary_path:
                self.glossary_path = Path(self.frontend_adapter.glossary_path)
        elif self.frontend_v2:
            self.frontend_adapter = V2FrontendAdapter(
                normalizer=None,
                sp_model=None,
                pinyin_vocab_path=str(self.pinyin_vocab_path),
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
        )
        self.device = getattr(self.model, "device", self.device)

        cfm = getattr(getattr(self.model, "s2mel", None), "models", {}).get("cfm")
        patch_cfm_solve_euler(cfm)

        if self.frontend_adapter is not None:
            tok = getattr(self.model, "tokenizer", None)
            normalizer = getattr(tok, "normalizer", None) if tok is not None else getattr(self.model, "normalizer", None)
            sp_model = getattr(tok, "sp_model", None) if tok is not None else None
            self.frontend_adapter.attach_model_components(normalizer=normalizer, sp_model=sp_model)

    def preprocess_text(self, text: str) -> str:
        """Apply optional v2 pronunciation/glossary frontend and validate against profile limits."""
        if self.frontend_adapter is not None:
            self.profile.validate_text(text)
            processed = self.text_preprocessor(text) if self.text_preprocessor is not None else text
            processed = self.frontend_adapter.normalize(processed)
            if not processed or not processed.strip():
                raise ValueError("Preprocessed text must not be empty.")
            return processed

        processed = self.text_preprocessor(text) if self.text_preprocessor is not None else text
        self.profile.validate_text(processed)
        return processed

    def prepare_cpu_inputs(
        self,
        text: str,
        spk_audio_prompt: str,
        emo_audio_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stage-1 CPU prefetch helper: run frontend v2 normalization/glossary and preload reference audio."""
        processed_text = self.preprocess_text(text)
        spk_key = _canonical_audio_key(spk_audio_prompt)
        emo_key = _canonical_audio_key(emo_audio_prompt) if emo_audio_prompt else spk_key
        same_emo_spk = emo_key == spk_key

        text_tokens: Optional[List[str]] = None
        if self.frontend_adapter is not None and self.frontend_adapter.sp_model is not None:
            text_tokens = self.frontend_adapter.tokenize_normalized(processed_text)

        prepared: Dict[str, Any] = {
            "text": processed_text,
            "raw_text": text,
            "frontend_v2_normalized": self.frontend_adapter is not None,
            "frontend_warnings": (
                list(self.frontend_adapter.last_warnings) if self.frontend_adapter is not None else []
            ),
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

        spk_key = _canonical_audio_key(spk_audio_prompt)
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
        spk_key = _canonical_audio_key(spk_audio_prompt)
        if not emo_audio_prompt:
            return spk_cond_emb, True

        emo_key = _canonical_audio_key(emo_audio_prompt)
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

    def synthesize_raw_segments(
        self,
        params: SynthesisParams,
        preloaded: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """Run GPU synthesis and return per-segment float32 waveforms plus timing breakdown."""
        if self.model is None:
            self.load()

        import torch  # type: ignore

        t0 = time.perf_counter()
        text = preloaded["text"] if (preloaded and "text" in preloaded) else self.preprocess_text(params.text)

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

        s2mel_dtype = torch.float16 if self.profile.s2mel_fp16 else None
        gpt_dtype = self.model.dtype
        raw_segments: List[np.ndarray] = []

        gpt_gen_time = 0.0
        gpt_fwd_time = 0.0
        s2mel_time = 0.0
        bigvgan_time = 0.0

        with torch.no_grad():
            for sent in segments:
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
                    codes, speech_conditioning_latent = self.model.gpt.inference_speech(
                        spk_cond_emb,
                        text_tokens,
                        emo_cond_emb,
                        cond_lengths=torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_cond_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_vec=emovec,
                        do_sample=True,
                        top_p=params.top_p,
                        top_k=params.top_k,
                        temperature=params.temperature,
                        num_return_sequences=1,
                        length_penalty=params.length_penalty,
                        num_beams=num_beams,
                        repetition_penalty=repetition_penalty,
                        max_generate_length=params.max_mel_tokens,
                    )
                gpt_gen_time += time.perf_counter() - m0

                code_lens_list = []
                max_code_len = 0
                for code in codes:
                    stop_positions = (code == self.model.stop_mel_token).nonzero(as_tuple=False)
                    code_len = stop_positions[0, 0].item() if stop_positions.numel() > 0 else len(code)
                    code_lens_list.append(code_len)
                    max_code_len = max(max_code_len, code_len)
                codes = codes[:, :max_code_len]
                code_lens = torch.LongTensor(code_lens_list).to(self.model.device)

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
                    s_infer = self.model.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1))
                    s_infer = s_infer.transpose(1, 2) + latent
                    target_lengths = (code_lens * 1.72).long()
                    cond = self.model.s2mel.models["length_regulator"](
                        s_infer, ylens=target_lengths, n_quantizers=3, f0=None
                    )[0]
                    cat_condition = torch.cat([prompt_condition, cond], dim=1)
                    vc_target = self.model.s2mel.models["cfm"].inference(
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
        raw_segments, timings = self.synthesize_raw_segments(params, preloaded=preloaded)
        t_enc = time.perf_counter()
        pcm16, save_evidence = apply_pre_pcm_peak_limit_v2(
            raw_segments,
            sampling_rate=DEFAULT_SAMPLING_RATE,
            interval_silence_ms=params.interval_silence_ms,
        )
        save_evidence["infer_v2_sha256"] = self.infer_v2_sha256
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
