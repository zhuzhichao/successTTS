"""FastAPI HTTP server for successTTS (/v3/synthesize compatible + /v4/batch)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .engine import (
    DEFAULT_SAMPLING_RATE,
    SAVE_POLICY_ID,
    SAVE_POLICY_MAX_FLOAT_PEAK,
    SuccessTTSEngine,
)
from .frontend import resolve_glossary_path
from .pipeline import AsyncDubbingPipeline, DubbingJob, PipelineOverloadedError
from .profiles import HardwareProfile, PROFILES, get_profile

DEFAULT_MAX_N = 8
DEFAULT_MAX_TEXT_CHARS = 500
DEFAULT_MAX_BATCH_ITEMS = 64
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 64 * 1024
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MIN_NUM_BEAMS = 1
MAX_NUM_BEAMS = 5
MIN_MAX_MEL_TOKENS = 1
MAX_MAX_MEL_TOKENS = 2000
MIN_CFG_RATE = 0.0
MAX_CFG_RATE = 2.0


class SynthesisV2Request(BaseModel):
    text: Optional[str] = None
    audio_path: Optional[str] = None
    cfg_rate: Optional[float] = None
    num_beams: Optional[int] = None
    max_mel_tokens: Optional[int] = None


class SynthesisV3Request(BaseModel):
    text: Optional[str] = None
    audio_path: Optional[str] = None
    emo_audio_path: Optional[str] = None
    emo_alpha: Optional[float] = None
    seed: int = 0
    strict_deterministic: bool = False
    target_duration: Optional[float] = None
    n: int = 1
    cfg_rate: Optional[float] = None
    repetition_penalty: Optional[float] = None
    num_beams: Optional[int] = None
    max_mel_tokens: Optional[int] = None


class BatchItemRequest(BaseModel):
    job_id: str = ""
    text: str
    audio_path: str
    emo_audio_path: Optional[str] = None
    emo_alpha: Optional[float] = None
    cfg_rate: Optional[float] = None
    repetition_penalty: Optional[float] = None
    num_beams: Optional[int] = None
    seed: int = 0
    strict_deterministic: bool = False
    max_mel_tokens: int = 1500
    output_path: Optional[str] = None


class BatchSynthesisRequest(BaseModel):
    items: List[BatchItemRequest] = Field(..., min_length=1)


def cache_path_for_key(ref_cache_dir: Path, key: str) -> Path:
    """Deterministic safe cache filename compatible with upstream IndexTTS server."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    basename = Path(key).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._")
    if not safe_name:
        safe_name = "reference.wav"
    return ref_cache_dir / f"{digest}_{safe_name[:96]}"


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` refers to a local loopback interface."""
    normalized = (host or "").strip().lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    return normalized in _LOOPBACK_HOSTS


def validate_bind_security(
    host: str,
    allowed_roots: Optional[Sequence[Union[str, Path]]],
    api_token: Optional[str],
) -> None:
    """Refuse non-loopback binding unless both ``allowed_roots`` and ``api_token`` are set."""
    if is_loopback_host(host):
        return
    has_roots = bool([r for r in (allowed_roots or ()) if str(r).strip()])
    has_token = bool((api_token or "").strip())
    if not has_roots or not has_token:
        missing = []
        if not has_roots:
            missing.append("--allowed-root (or SUCCESSTTS_ALLOWED_ROOT)")
        if not has_token:
            missing.append("--api-token (or SUCCESSTTS_API_TOKEN)")
        raise ValueError(
            f"Refusing to start on non-loopback host '{host}' without "
            + " and ".join(missing)
            + "."
        )


def _validate_path_allowed(
    path: Path,
    allowed_roots: Sequence[Path],
    label: str = "path",
) -> Path:
    """Ensure ``path`` resolves (following all symlinks) inside one of ``allowed_roots``."""
    if not allowed_roots:
        return path
    real_target = os.path.realpath(os.fspath(path))
    for root in allowed_roots:
        real_root = os.path.realpath(os.fspath(root))
        try:
            if os.path.commonpath([real_target, real_root]) == real_root:
                return Path(real_target)
        except ValueError:
            continue
    raise HTTPException(
        status_code=403,
        detail=f"{label} is outside allowed roots: {path}",
    )


_validate_allowed_path = _validate_path_allowed


def _resolve_audio_path(
    ref_cache_dir: Path,
    audio_key: str,
    allowed_roots: Sequence[Path] = (),
) -> Path:
    cached = cache_path_for_key(ref_cache_dir, audio_key)
    if cached.is_file():
        return cached
    direct = Path(audio_key)
    resolved = _validate_path_allowed(direct, allowed_roots, label="audio_path")
    if resolved.is_file():
        return resolved
    raise HTTPException(status_code=400, detail=f"reference audio not found or not uploaded: {audio_key}")


def create_app(
    profile: Union[str, HardwareProfile] = "pc_16g",
    engine: Optional[SuccessTTSEngine] = None,
    pipeline: Optional[AsyncDubbingPipeline] = None,
    data_root: Optional[Union[str, Path]] = None,
    frontend_v2: Optional[bool] = None,
    glossary_path: Optional[Union[str, Path]] = None,
    allowed_roots: Optional[Sequence[Union[str, Path]]] = None,
    host: str = "127.0.0.1",
    api_token: Optional[str] = None,
    max_n: int = DEFAULT_MAX_N,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    max_batch_items: int = DEFAULT_MAX_BATCH_ITEMS,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_pending_jobs: int = 64,
    max_consecutive_gpu_failures: int = 3,
    max_gpu_stall_s: float = 300.0,
) -> FastAPI:
    """Create a FastAPI application wired to ``SuccessTTSEngine`` and ``AsyncDubbingPipeline``."""
    if max_n < 1:
        raise ValueError(f"max_n must be >= 1, got {max_n}")
    if max_text_chars < 1:
        raise ValueError(f"max_text_chars must be >= 1, got {max_text_chars}")
    if max_batch_items < 1:
        raise ValueError(f"max_batch_items must be >= 1, got {max_batch_items}")
    if max_upload_bytes < 1:
        raise ValueError(f"max_upload_bytes must be >= 1, got {max_upload_bytes}")

    resolved_profile = get_profile(profile)
    base_dir = Path(data_root) if data_root is not None else Path(os.environ.get("SUCCESSTTS_DATA_ROOT", "."))
    ref_cache_dir = base_dir / "ref_cache"
    resolved_allowed_roots: Tuple[Path, ...] = tuple(
        Path(os.path.realpath(os.fspath(root))) for root in (allowed_roots or ()) if str(root).strip()
    )
    resolved_api_token: Optional[str] = (api_token or "").strip() or None
    validate_bind_security(host, resolved_allowed_roots, resolved_api_token)

    frontend_v2_enabled = (
        bool(frontend_v2)
        if frontend_v2 is not None
        else (bool(engine.frontend_v2) if engine is not None else False)
    )
    if glossary_path is not None:
        resolved_glossary_str: Optional[str] = str(resolve_glossary_path(glossary_path))
    elif engine is not None and engine.glossary_path is not None:
        resolved_glossary_str = str(engine.glossary_path)
    elif frontend_v2_enabled:
        resolved_glossary_str = str(resolve_glossary_path(None))
    else:
        resolved_glossary_str = None

    state: Dict[str, Any] = {
        "profile": resolved_profile,
        "engine": engine,
        "pipeline": pipeline,
        "owns_pipeline": False,
        "ref_cache_dir": ref_cache_dir,
        "allowed_roots": resolved_allowed_roots,
        "api_token": resolved_api_token,
        "max_n": int(max_n),
        "max_text_chars": int(max_text_chars),
        "max_batch_items": int(max_batch_items),
        "max_upload_bytes": int(max_upload_bytes),
        "frontend_v2": frontend_v2_enabled,
        "glossary_path": resolved_glossary_str,
    }

    if state["pipeline"] is None and state["engine"] is not None:
        state["pipeline"] = AsyncDubbingPipeline(
            engine=state["engine"],
            profile=resolved_profile,
            max_pending_jobs=max_pending_jobs,
            max_consecutive_gpu_failures=max_consecutive_gpu_failures,
            max_gpu_stall_s=max_gpu_stall_s,
        )
        state["owns_pipeline"] = True

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ref_cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            yield
        finally:
            if state["owns_pipeline"] and state["pipeline"] is not None:
                state["pipeline"].shutdown(wait=True)

    app = FastAPI(
        title="successTTS",
        version="0.1.0",
        description="IndexTTS 2.0 derivative dubbing server with 3-stage async prefetch pipeline.",
        lifespan=lifespan,
    )
    app.state.successtts = state

    @app.middleware("http")
    async def _upload_content_length_guard(request: Request, call_next):
        if request.url.path == "/v1/upload_audio":
            raw_cl = request.headers.get("content-length")
            if raw_cl is not None:
                try:
                    cl_val = int(raw_cl)
                except ValueError:
                    return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
                limit = state["max_upload_bytes"]
                if cl_val > limit:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "detail": f"Uploaded audio exceeds maximum allowed size of {limit} bytes"
                        },
                    )
        return await call_next(request)

    def _get_pipeline() -> AsyncDubbingPipeline:
        pipe = state["pipeline"]
        if pipe is None:
            raise HTTPException(status_code=503, detail="TTS pipeline is not initialized.")
        return pipe

    def _infer_v2_sha256() -> str:
        eng = state["engine"]
        return eng.infer_v2_sha256 if eng is not None else ""

    def _verify_api_token(authorization: Optional[str]) -> None:
        expected = state["api_token"]
        if not expected:
            return
        auth_header = authorization if isinstance(authorization, str) else ""
        if not auth_header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
        provided = auth_header[len("Bearer "):]
        try:
            matched = hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
        except (UnicodeEncodeError, TypeError):
            matched = False
        if not matched:
            raise HTTPException(status_code=401, detail="Invalid API token")

    def _validate_synthesis_bounds(
        num_beams: Optional[int],
        max_mel_tokens: Optional[int],
        cfg_rate: Optional[float],
        prefix: str = "",
    ) -> None:
        if num_beams is not None and (num_beams < MIN_NUM_BEAMS or num_beams > MAX_NUM_BEAMS):
            raise HTTPException(
                status_code=400,
                detail=f"{prefix}num_beams ({num_beams}) must be between {MIN_NUM_BEAMS} and {MAX_NUM_BEAMS}",
            )
        if max_mel_tokens is not None and (
            max_mel_tokens < MIN_MAX_MEL_TOKENS or max_mel_tokens > MAX_MAX_MEL_TOKENS
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{prefix}max_mel_tokens ({max_mel_tokens}) must be between "
                    f"{MIN_MAX_MEL_TOKENS} and {MAX_MAX_MEL_TOKENS}"
                ),
            )
        if cfg_rate is not None and (
            math.isnan(cfg_rate) or math.isinf(cfg_rate) or cfg_rate < MIN_CFG_RATE or cfg_rate > MAX_CFG_RATE
        ):
            raise HTTPException(
                status_code=400,
                detail=f"{prefix}cfg_rate ({cfg_rate}) must be between {MIN_CFG_RATE} and {MAX_CFG_RATE}",
            )

    def _validate_request_text(text: str) -> None:
        if len(text) > state["max_text_chars"]:
            raise HTTPException(
                status_code=400,
                detail=f"text length ({len(text)}) exceeds max_text_chars ({state['max_text_chars']})",
            )
        try:
            resolved_profile.validate_text(text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> Any:
        pipe = state["pipeline"]
        gpu_alive = pipe.is_gpu_alive if pipe is not None else True
        healthy = pipe.is_healthy if pipe is not None else True
        consecutive_failures = pipe.consecutive_gpu_failures if pipe is not None else 0
        max_failures = pipe.max_consecutive_gpu_failures if pipe is not None else 3
        oom_events = pipe.oom_events if pipe is not None else 0
        last_completed_at = pipe.last_completed_at if pipe is not None else None
        gpu_inflight_s = pipe.gpu_inflight_s if pipe is not None else None
        pending_jobs = pipe.pending_jobs if pipe is not None else 0
        max_pending = pipe.max_pending_jobs if pipe is not None else 64
        payload: Dict[str, Any] = {
            "status": "healthy" if healthy else "unhealthy",
            "gpu_alive": gpu_alive,
            "consecutive_gpu_failures": consecutive_failures,
            "max_consecutive_gpu_failures": max_failures,
            "oom_events": oom_events,
            "last_completed_at": last_completed_at,
            "gpu_inflight_s": gpu_inflight_s,
            "pending_jobs": pending_jobs,
            "max_pending_jobs": max_pending,
            "engine": "successTTS",
            "model_type": "IndexTTS2",
            "profile": resolved_profile.name,
            "backend": resolved_profile.backend,
            "max_chars": resolved_profile.max_chars,
            "infer_v2_sha256": _infer_v2_sha256(),
            "save_policy_id": SAVE_POLICY_ID,
            "save_policy_max_float_peak": SAVE_POLICY_MAX_FLOAT_PEAK,
            "frontend_v2": state["frontend_v2"],
            "glossary_path": state["glossary_path"],
        }
        if not healthy:
            reason = (
                pipe.unhealthy_reason
                if pipe is not None and pipe.unhealthy_reason
                else "GPU consumer thread is not alive"
            )
            payload["reason"] = reason
            payload["fatal_error"] = reason
            return JSONResponse(status_code=503, content=payload)
        return payload

    @app.post("/v1/upload_audio")
    def upload_audio(
        full_path: str = Form(...),
        audio: UploadFile = File(...),
        authorization: Optional[str] = Header(default=None),
        content_length: Optional[str] = Header(default=None, alias="Content-Length"),
    ) -> Dict[str, str]:
        _verify_api_token(authorization)
        limit = state["max_upload_bytes"]
        if isinstance(content_length, str) and content_length.strip():
            try:
                declared_len = int(content_length.strip())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid Content-Length header") from exc
            if declared_len > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded audio exceeds maximum allowed size of {limit} bytes",
                )
        ref_cache_dir.mkdir(parents=True, exist_ok=True)
        destination = cache_path_for_key(ref_cache_dir, full_path)
        temporary = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.part")
        chunk_size = min(_UPLOAD_CHUNK_BYTES, limit + 1)
        total_bytes = 0
        try:
            with temporary.open("wb") as output:
                while chunk := audio.file.read(chunk_size):
                    total_bytes += len(chunk)
                    if total_bytes > limit:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Uploaded audio exceeds maximum allowed size of {limit} bytes",
                        )
                    output.write(chunk)
            temporary.replace(destination)
        finally:
            audio.file.close()
            if temporary.exists():
                temporary.unlink()
        return {"original_file": full_path, "stored_file": str(destination)}

    @app.post("/v2/synthesize")
    def synthesize_v2(
        request: SynthesisV2Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Response:
        _verify_api_token(authorization)
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        if not request.audio_path:
            raise HTTPException(status_code=400, detail="audio_path is required")

        _validate_request_text(request.text)
        _validate_synthesis_bounds(request.num_beams, request.max_mel_tokens, request.cfg_rate)

        reference = _resolve_audio_path(ref_cache_dir, request.audio_path, resolved_allowed_roots)
        pipe = _get_pipeline()
        try:
            job = DubbingJob(
                text=request.text,
                spk_audio_prompt=str(reference),
                cfg_rate=request.cfg_rate,
                num_beams=request.num_beams,
                max_mel_tokens=request.max_mel_tokens if request.max_mel_tokens is not None else 1500,
            )
            out = pipe.submit(job).result()
            return Response(content=out.wav_bytes, media_type="audio/wav")
        except PipelineOverloadedError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v3/synthesize")
    def synthesize_v3(
        request: SynthesisV3Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_api_token(authorization)
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        if not request.audio_path:
            raise HTTPException(status_code=400, detail="audio_path is required")
        if request.n < 1 or request.n > state["max_n"]:
            raise HTTPException(
                status_code=400,
                detail=f"n must be between 1 and {state['max_n']}",
            )

        _validate_request_text(request.text)
        _validate_synthesis_bounds(request.num_beams, request.max_mel_tokens, request.cfg_rate)

        reference = _resolve_audio_path(ref_cache_dir, request.audio_path, resolved_allowed_roots)
        emotion_reference = (
            _resolve_audio_path(ref_cache_dir, request.emo_audio_path, resolved_allowed_roots)
            if request.emo_audio_path
            else None
        )

        started = time.perf_counter()
        pipe = _get_pipeline()
        jobs = [
            DubbingJob(
                job_id=f"cand_{idx}",
                text=request.text,
                spk_audio_prompt=str(reference),
                emo_audio_prompt=str(emotion_reference) if emotion_reference else None,
                emo_alpha=request.emo_alpha,
                cfg_rate=request.cfg_rate,
                repetition_penalty=request.repetition_penalty,
                num_beams=request.num_beams,
                max_mel_tokens=request.max_mel_tokens if request.max_mel_tokens is not None else 1500,
                seed=request.seed + idx,
                strict_deterministic=request.strict_deterministic,
            )
            for idx in range(request.n)
        ]

        try:
            outputs = pipe.run_batch(jobs)
        except PipelineOverloadedError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        infer_sha = _infer_v2_sha256()
        candidates = []
        sr = DEFAULT_SAMPLING_RATE
        aggregated_warnings: List[str] = []
        seen_warnings: set[str] = set()
        for idx, out in enumerate(outputs):
            sr = out.sampling_rate
            evidence = dict(out.save_evidence or {})
            evidence["infer_v2_sha256"] = evidence.get("infer_v2_sha256", infer_sha)
            evidence["policy_id"] = evidence.get("policy_id") or SAVE_POLICY_ID
            item_warnings = list(
                out.frontend_warnings
                if getattr(out, "frontend_warnings", None)
                else (evidence.get("frontend_warnings") or [])
            )
            evidence["frontend_warnings"] = list(item_warnings)
            for w in item_warnings:
                if w not in seen_warnings:
                    seen_warnings.add(w)
                    aggregated_warnings.append(w)
            candidates.append(
                {
                    "index": idx,
                    "wav_b64": base64.b64encode(out.wav_bytes).decode("ascii"),
                    "duration": out.duration,
                    "seed": out.seed,
                    "save_policy": evidence,
                    "save_evidence": evidence,
                    "frontend_warnings": item_warnings,
                }
            )

        return {
            "candidates": candidates,
            "sr": sr,
            "duration_control": False,
            "elapsed": time.perf_counter() - started,
            "infer_v2_sha256": infer_sha,
            "save_policy_id": SAVE_POLICY_ID,
            "profile": resolved_profile.name,
            "frontend_warnings": aggregated_warnings,
        }

    @app.post("/v4/batch")
    def synthesize_v4_batch(
        request: BatchSynthesisRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _verify_api_token(authorization)
        if len(request.items) < 1 or len(request.items) > state["max_batch_items"]:
            raise HTTPException(
                status_code=400,
                detail=f"items count ({len(request.items)}) must be between 1 and {state['max_batch_items']}",
            )
        for idx, item in enumerate(request.items):
            if len(item.text) > state["max_text_chars"]:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"items[{idx}].text length ({len(item.text)}) "
                        f"exceeds max_text_chars ({state['max_text_chars']})"
                    ),
                )
            _validate_synthesis_bounds(
                item.num_beams,
                item.max_mel_tokens,
                item.cfg_rate,
                prefix=f"items[{idx}].",
            )

        started = time.perf_counter()
        pipe = _get_pipeline()

        results: List[Optional[Dict[str, Any]]] = [None] * len(request.items)
        prepared_jobs: List[Tuple[int, str, DubbingJob]] = []

        for idx, item in enumerate(request.items):
            job_id = item.job_id or f"batch_{idx}"
            try:
                resolved_profile.validate_text(item.text)
                reference = _resolve_audio_path(ref_cache_dir, item.audio_path, resolved_allowed_roots)
                emotion_reference = (
                    _resolve_audio_path(ref_cache_dir, item.emo_audio_path, resolved_allowed_roots)
                    if item.emo_audio_path
                    else None
                )
                resolved_output_path: Optional[str] = None
                if item.output_path:
                    resolved_output_path = str(
                        _validate_path_allowed(
                            Path(item.output_path), resolved_allowed_roots, label="output_path"
                        )
                    )

                job = DubbingJob(
                    job_id=job_id,
                    text=item.text,
                    spk_audio_prompt=str(reference),
                    emo_audio_prompt=str(emotion_reference) if emotion_reference else None,
                    emo_alpha=item.emo_alpha,
                    cfg_rate=item.cfg_rate,
                    repetition_penalty=item.repetition_penalty,
                    num_beams=item.num_beams,
                    seed=item.seed,
                    strict_deterministic=item.strict_deterministic,
                    max_mel_tokens=item.max_mel_tokens,
                    output_path=resolved_output_path,
                )
                prepared_jobs.append((idx, job_id, job))
            except HTTPException as exc:
                results[idx] = {
                    "ok": False,
                    "index": idx,
                    "job_id": job_id,
                    "error": str(exc.detail),
                    "frontend_warnings": [],
                }
            except Exception as exc:
                results[idx] = {
                    "ok": False,
                    "index": idx,
                    "job_id": job_id,
                    "error": str(exc),
                    "frontend_warnings": [],
                }

        submitted: List[Tuple[int, str, Any]] = []
        if prepared_jobs:
            try:
                futures = pipe.submit_batch([job for _, _, job in prepared_jobs])
            except PipelineOverloadedError as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            submitted = [
                (idx, job_id, fut)
                for (idx, job_id, _), fut in zip(prepared_jobs, futures)
            ]

        infer_sha = _infer_v2_sha256()
        batch_warnings: List[str] = []
        for idx, job_id, fut in submitted:
            try:
                out = fut.result()
                evidence = dict(out.save_evidence or {})
                evidence["infer_v2_sha256"] = evidence.get("infer_v2_sha256", infer_sha)
                evidence["policy_id"] = evidence.get("policy_id") or SAVE_POLICY_ID
                item_warnings = list(
                    out.frontend_warnings
                    if getattr(out, "frontend_warnings", None)
                    else (evidence.get("frontend_warnings") or [])
                )
                evidence["frontend_warnings"] = list(item_warnings)
                batch_warnings.extend(item_warnings)
                results[idx] = {
                    "ok": True,
                    "index": idx,
                    "job_id": out.job_id,
                    "wav_b64": base64.b64encode(out.wav_bytes).decode("ascii"),
                    "sr": out.sampling_rate,
                    "duration": out.duration,
                    "seed": out.seed,
                    "output_path": out.output_path,
                    "save_evidence": evidence,
                    "frontend_warnings": item_warnings,
                    "timings": out.timings,
                }
            except Exception as exc:
                results[idx] = {
                    "ok": False,
                    "index": idx,
                    "job_id": job_id,
                    "error": str(exc),
                    "frontend_warnings": [],
                }

        final_results = [r for r in results if r is not None]
        succeeded = sum(1 for r in final_results if r.get("ok"))
        return {
            "count": len(final_results),
            "succeeded": succeeded,
            "failed": len(final_results) - succeeded,
            "results": final_results,
            "frontend_warnings": batch_warnings,
            "elapsed": time.perf_counter() - started,
            "profile": resolved_profile.name,
            "save_policy_id": SAVE_POLICY_ID,
            "infer_v2_sha256": infer_sha,
        }

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the successTTS HTTP server.")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="pc_16g",
        help="Hardware profile preset (default: pc_16g).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8300, help="Bind port (default: 8300).")
    parser.add_argument(
        "--allowed-root",
        action="append",
        default=None,
        help=(
            "Optional directory allowlist for direct audio_path/output_path access "
            "(can be specified multiple times; env: SUCCESSTTS_ALLOWED_ROOT)."
        ),
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("SUCCESSTTS_MODEL_DIR", ""),
        help="Path to IndexTTS2 checkpoints directory.",
    )
    parser.add_argument(
        "--cfg-path",
        default=os.environ.get("SUCCESSTTS_CFG_PATH", ""),
        help="Path to config.yaml (defaults to <model-dir>/config.yaml).",
    )
    parser.add_argument(
        "--indextts-repo",
        default=os.environ.get("SUCCESSTTS_INDEXTTS_REPO", ""),
        help="Path to upstream index-tts repository directory.",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("SUCCESSTTS_DATA_ROOT", os.environ.get("INDEXTTS_DATA_ROOT", ".")),
        help="Runtime data root directory for ref_cache.",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("DEVICE", "") or None,
        help="Optional torch device override (e.g., cuda:0, cpu).",
    )
    parser.add_argument(
        "--frontend-v2",
        action="store_true",
        default=os.environ.get("SUCCESSTTS_FRONTEND_V2", "").strip().lower() in {"1", "true", "yes", "on"},
        help="Enable IndexTTS 2.0 pronunciation annotation (<word|reading>) and safe glossary frontend.",
    )
    parser.add_argument(
        "--glossary-path",
        default=os.environ.get("SUCCESSTTS_GLOSSARY_PATH", "") or None,
        help=(
            "Glossary YAML path or built-in preset name "
            "(glossary_a_pinyin.yaml / glossary_b_homophone.yaml; default: glossary_a_pinyin.yaml when --frontend-v2 is set)."
        ),
    )
    parser.add_argument(
        "--pinyin-vocab-path",
        default=os.environ.get("SUCCESSTTS_PINYIN_VOCAB_PATH", "") or None,
        help="Optional path to checkpoints/pinyin.vocab for --frontend-v2.",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Override profile.micro_batch_size for single-process GPU micro-batching (e.g., 1, 2, 4).",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("SUCCESSTTS_API_TOKEN", "") or None,
        help="Optional Bearer API token (env: SUCCESSTTS_API_TOKEN). Required when binding to non-loopback host.",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=DEFAULT_MAX_N,
        help=f"Maximum candidate count n for /v3/synthesize (default: {DEFAULT_MAX_N}).",
    )
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=DEFAULT_MAX_TEXT_CHARS,
        help=f"Maximum input text length in characters (default: {DEFAULT_MAX_TEXT_CHARS}).",
    )
    parser.add_argument(
        "--max-batch-items",
        type=int,
        default=DEFAULT_MAX_BATCH_ITEMS,
        help=f"Maximum items per /v4/batch request (default: {DEFAULT_MAX_BATCH_ITEMS}).",
    )
    parser.add_argument(
        "--max-upload-bytes",
        type=int,
        default=DEFAULT_MAX_UPLOAD_BYTES,
        help=f"Maximum upload size in bytes for /v1/upload_audio (default: {DEFAULT_MAX_UPLOAD_BYTES}).",
    )
    parser.add_argument(
        "--max-pending-jobs",
        type=int,
        default=64,
        help="Maximum pending jobs in AsyncDubbingPipeline before returning HTTP 429 (default: 64).",
    )
    parser.add_argument(
        "--max-consecutive-gpu-failures",
        type=int,
        default=3,
        help="Consecutive GPU runtime errors before /health returns 503 (default: 3).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    allowed_roots: List[str] = []
    if args.allowed_root:
        allowed_roots.extend(args.allowed_root)
    else:
        env_roots = os.environ.get("SUCCESSTTS_ALLOWED_ROOT", "").strip()
        if env_roots:
            allowed_roots.extend(r for r in env_roots.split(os.pathsep) if r.strip())

    api_token: Optional[str] = (args.api_token or "").strip() or None
    try:
        validate_bind_security(args.host, allowed_roots, api_token)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if not args.model_dir:
        raise SystemExit("--model-dir (or SUCCESSTTS_MODEL_DIR) is required to start the server.")

    profile = get_profile(args.profile)
    if args.micro_batch_size is not None:
        if args.micro_batch_size < 1:
            raise SystemExit("--micro-batch-size must be >= 1.")
        profile = profile.with_overrides(micro_batch_size=int(args.micro_batch_size))
    engine = SuccessTTSEngine(
        profile=profile,
        model_dir=args.model_dir,
        cfg_path=args.cfg_path or None,
        indextts_repo_dir=args.indextts_repo or None,
        device=args.device,
        lazy_load=False,
        frontend_v2=args.frontend_v2,
        glossary_path=args.glossary_path,
        pinyin_vocab_path=args.pinyin_vocab_path,
    )

    app = create_app(
        profile=profile,
        engine=engine,
        data_root=args.data_root,
        frontend_v2=engine.frontend_v2,
        glossary_path=engine.glossary_path,
        allowed_roots=allowed_roots or None,
        host=args.host,
        api_token=api_token,
        max_n=args.max_n,
        max_text_chars=args.max_text_chars,
        max_batch_items=args.max_batch_items,
        max_upload_bytes=args.max_upload_bytes,
        max_pending_jobs=args.max_pending_jobs,
        max_consecutive_gpu_failures=args.max_consecutive_gpu_failures,
    )
    print(
        f"successTTS server starting on {args.host}:{args.port} "
        f"(profile={profile.name}, backend={profile.backend}, device={engine.device}, "
        f"frontend_v2={engine.frontend_v2}, glossary={engine.glossary_path})",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
