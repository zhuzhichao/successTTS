"""FastAPI HTTP server for successTTS (/v3/synthesize compatible + /v4/batch)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .engine import (
    DEFAULT_SAMPLING_RATE,
    SAVE_POLICY_ID,
    SAVE_POLICY_MAX_FLOAT_PEAK,
    SuccessTTSEngine,
)
from .frontend import resolve_glossary_path
from .pipeline import AsyncDubbingPipeline, DubbingJob
from .profiles import HardwareProfile, PROFILES, get_profile


class SynthesisV2Request(BaseModel):
    text: Optional[str] = None
    audio_path: Optional[str] = None


class SynthesisV3Request(BaseModel):
    text: Optional[str] = None
    audio_path: Optional[str] = None
    emo_audio_path: Optional[str] = None
    emo_alpha: float = 0.8
    seed: int = 0
    target_duration: Optional[float] = None
    n: int = 1
    cfg_rate: Optional[float] = None
    repetition_penalty: Optional[float] = None
    num_beams: Optional[int] = None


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


def _resolve_audio_path(ref_cache_dir: Path, audio_key: str) -> Path:
    cached = cache_path_for_key(ref_cache_dir, audio_key)
    if cached.is_file():
        return cached
    direct = Path(audio_key)
    if direct.is_file():
        return direct
    raise HTTPException(status_code=400, detail=f"reference audio not found or not uploaded: {audio_key}")


def create_app(
    profile: Union[str, HardwareProfile] = "pc_16g",
    engine: Optional[SuccessTTSEngine] = None,
    pipeline: Optional[AsyncDubbingPipeline] = None,
    data_root: Optional[Union[str, Path]] = None,
    frontend_v2: Optional[bool] = None,
    glossary_path: Optional[Union[str, Path]] = None,
) -> FastAPI:
    """Create a FastAPI application wired to ``SuccessTTSEngine`` and ``AsyncDubbingPipeline``."""
    resolved_profile = get_profile(profile)
    base_dir = Path(data_root) if data_root is not None else Path(os.environ.get("SUCCESSTTS_DATA_ROOT", "."))
    ref_cache_dir = base_dir / "ref_cache"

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
        "frontend_v2": frontend_v2_enabled,
        "glossary_path": resolved_glossary_str,
    }

    if state["pipeline"] is None and state["engine"] is not None:
        state["pipeline"] = AsyncDubbingPipeline(engine=state["engine"], profile=resolved_profile)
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

    def _get_pipeline() -> AsyncDubbingPipeline:
        pipe = state["pipeline"]
        if pipe is None:
            raise HTTPException(status_code=503, detail="TTS pipeline is not initialized.")
        return pipe

    def _infer_v2_sha256() -> str:
        eng = state["engine"]
        return eng.infer_v2_sha256 if eng is not None else ""

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "healthy",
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

    @app.post("/v1/upload_audio")
    def upload_audio(full_path: str = Form(...), audio: UploadFile = File(...)) -> Dict[str, str]:
        ref_cache_dir.mkdir(parents=True, exist_ok=True)
        destination = cache_path_for_key(ref_cache_dir, full_path)
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with temporary.open("wb") as output:
                while chunk := audio.file.read(1024 * 1024):
                    output.write(chunk)
            temporary.replace(destination)
        finally:
            audio.file.close()
            if temporary.exists():
                temporary.unlink()
        return {"original_file": full_path, "stored_file": str(destination)}

    @app.post("/v2/synthesize")
    def synthesize_v2(request: SynthesisV2Request) -> Response:
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        if not request.audio_path:
            raise HTTPException(status_code=400, detail="audio_path is required")

        try:
            resolved_profile.validate_text(request.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        reference = _resolve_audio_path(ref_cache_dir, request.audio_path)
        pipe = _get_pipeline()
        try:
            out = pipe.submit(DubbingJob(text=request.text, spk_audio_prompt=str(reference))).result()
            return Response(content=out.wav_bytes, media_type="audio/wav")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v3/synthesize")
    def synthesize_v3(request: SynthesisV3Request) -> Dict[str, Any]:
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        if not request.audio_path:
            raise HTTPException(status_code=400, detail="audio_path is required")
        if request.n < 1:
            raise HTTPException(status_code=400, detail="n must be at least 1")

        try:
            resolved_profile.validate_text(request.text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        reference = _resolve_audio_path(ref_cache_dir, request.audio_path)
        emotion_reference = (
            _resolve_audio_path(ref_cache_dir, request.emo_audio_path)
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
                seed=request.seed + idx,
            )
            for idx in range(request.n)
        ]

        try:
            outputs = pipe.run_batch(jobs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        infer_sha = _infer_v2_sha256()
        candidates = []
        sr = DEFAULT_SAMPLING_RATE
        for idx, out in enumerate(outputs):
            sr = out.sampling_rate
            evidence = dict(out.save_evidence or {})
            evidence["infer_v2_sha256"] = evidence.get("infer_v2_sha256", infer_sha)
            evidence["policy_id"] = evidence.get("policy_id") or SAVE_POLICY_ID
            candidates.append(
                {
                    "index": idx,
                    "wav_b64": base64.b64encode(out.wav_bytes).decode("ascii"),
                    "duration": out.duration,
                    "seed": out.seed,
                    "save_policy": evidence,
                    "save_evidence": evidence,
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
        }

    @app.post("/v4/batch")
    def synthesize_v4_batch(request: BatchSynthesisRequest) -> Dict[str, Any]:
        started = time.perf_counter()
        pipe = _get_pipeline()

        jobs: List[DubbingJob] = []
        for idx, item in enumerate(request.items):
            try:
                resolved_profile.validate_text(item.text)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"item[{idx}]: {exc}") from exc

            reference = _resolve_audio_path(ref_cache_dir, item.audio_path)
            emotion_reference = (
                _resolve_audio_path(ref_cache_dir, item.emo_audio_path)
                if item.emo_audio_path
                else None
            )
            jobs.append(
                DubbingJob(
                    job_id=item.job_id or f"batch_{idx}",
                    text=item.text,
                    spk_audio_prompt=str(reference),
                    emo_audio_prompt=str(emotion_reference) if emotion_reference else None,
                    emo_alpha=item.emo_alpha,
                    cfg_rate=item.cfg_rate,
                    repetition_penalty=item.repetition_penalty,
                    num_beams=item.num_beams,
                    seed=item.seed,
                    output_path=item.output_path,
                )
            )

        try:
            outputs = pipe.run_batch(jobs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        infer_sha = _infer_v2_sha256()
        results = []
        for idx, out in enumerate(outputs):
            evidence = dict(out.save_evidence or {})
            evidence["infer_v2_sha256"] = evidence.get("infer_v2_sha256", infer_sha)
            evidence["policy_id"] = evidence.get("policy_id") or SAVE_POLICY_ID
            results.append(
                {
                    "index": idx,
                    "job_id": out.job_id,
                    "wav_b64": base64.b64encode(out.wav_bytes).decode("ascii"),
                    "sr": out.sampling_rate,
                    "duration": out.duration,
                    "seed": out.seed,
                    "output_path": out.output_path,
                    "save_evidence": evidence,
                    "timings": out.timings,
                }
            )

        return {
            "count": len(results),
            "results": results,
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
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8300, help="Bind port (default: 8300).")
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
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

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
