"""Three-stage asynchronous prefetch dubbing pipeline (CPU prefetch -> GPU -> CPU encode)."""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .engine import (
    DEFAULT_SAMPLING_RATE,
    SuccessTTSEngine,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
)
from .profiles import HardwareProfile, get_profile

_SENTINEL = object()


@dataclass
class DubbingJob:
    """Input job submitted to ``AsyncDubbingPipeline``."""

    text: str
    spk_audio_prompt: str
    job_id: str = ""
    emo_audio_prompt: Optional[str] = None
    emo_alpha: Optional[float] = None
    cfg_rate: Optional[float] = None
    repetition_penalty: Optional[float] = None
    num_beams: Optional[int] = None
    diffusion_steps: Optional[int] = None
    seed: int = 0
    interval_silence_ms: int = 200
    output_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_synthesis_params(self) -> SynthesisParams:
        return SynthesisParams(
            text=self.text,
            spk_audio_prompt=self.spk_audio_prompt,
            emo_audio_prompt=self.emo_audio_prompt,
            emo_alpha=self.emo_alpha,
            cfg_rate=self.cfg_rate,
            repetition_penalty=self.repetition_penalty,
            num_beams=self.num_beams,
            diffusion_steps=self.diffusion_steps,
            seed=self.seed,
            interval_silence_ms=self.interval_silence_ms,
            output_path=self.output_path,
        )


@dataclass
class DubbingOutput:
    """Output produced by ``AsyncDubbingPipeline`` for a completed ``DubbingJob``."""

    job_id: str
    wav_bytes: bytes
    sampling_rate: int
    duration: float
    seed: int
    save_evidence: Dict[str, Any]
    output_path: Optional[str] = None
    timings: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


PrefetchFn = Callable[[DubbingJob], Dict[str, Any]]
BackendFn = Callable[[DubbingJob, Dict[str, Any]], Any]
EncodeFn = Callable[[DubbingJob, Any], Tuple[bytes, int, float, Dict[str, Any]]]


class AsyncDubbingPipeline:
    """Three-stage asynchronous prefetch pipeline for game dubbing.

    Stage 1 (CPU ThreadPoolExecutor):
        Validates/normalizes text and prefetches/resamples reference audio.
    Bounded ``gpu_queue`` (maxsize = ``prefetch_size``):
        Smoothly feeds Stage 2 while bounding memory footprint.
    Stage 2 (Single dedicated GPU thread):
        Exclusively owns GPU execution with zero lock contention.
    Bounded ``encode_queue`` (maxsize = ``output_queue_size``):
        Decouples GPU generation from WAV encoding and optional disk writes.
    Stage 3 (CPU ThreadPoolExecutor):
        Applies ``pre_pcm_peak_limit_v2``, encodes PCM16 WAV in memory,
        optionally writes to ``job.output_path``, and resolves the job's ``Future``.
    """

    def __init__(
        self,
        engine: Optional[SuccessTTSEngine] = None,
        profile: Optional[Union[str, HardwareProfile]] = None,
        prefetch_size: Optional[int] = None,
        output_queue_size: Optional[int] = None,
        prefetch_workers: Optional[int] = None,
        encode_workers: Optional[int] = None,
        prefetch_fn: Optional[PrefetchFn] = None,
        backend_fn: Optional[BackendFn] = None,
        encode_fn: Optional[EncodeFn] = None,
    ) -> None:
        if engine is None and backend_fn is None:
            raise ValueError("Either 'engine' or 'backend_fn' must be provided.")

        if profile is not None:
            self.profile = get_profile(profile)
        elif engine is not None:
            self.profile = engine.profile
        else:
            self.profile = get_profile("pc_16g")

        self.engine = engine
        self._prefetch_fn = prefetch_fn or self._default_prefetch
        self._backend_fn = backend_fn or self._default_backend
        self._encode_fn = encode_fn or self._default_encode

        self.prefetch_size = max(1, int(prefetch_size if prefetch_size is not None else self.profile.prefetch_size))
        self.output_queue_size = max(1, int(output_queue_size if output_queue_size is not None else self.prefetch_size))
        self.prefetch_workers = max(
            1, int(prefetch_workers if prefetch_workers is not None else self.profile.recommended_workers)
        )
        self.encode_workers = max(
            1, int(encode_workers if encode_workers is not None else self.profile.recommended_workers)
        )

        self._gpu_queue: "queue.Queue[Any]" = queue.Queue(maxsize=self.prefetch_size)
        self._encode_queue: "queue.Queue[Any]" = queue.Queue(maxsize=self.output_queue_size)

        self._state_lock = threading.Lock()
        self._closed = False
        self._shutdown_done = False

        self._prefetch_executor = ThreadPoolExecutor(
            max_workers=self.prefetch_workers,
            thread_name_prefix="successtts-prefetch",
        )
        self._encode_executor = ThreadPoolExecutor(
            max_workers=self.encode_workers,
            thread_name_prefix="successtts-encode",
        )
        self._encode_worker_futures = [
            self._encode_executor.submit(self._encode_loop) for _ in range(self.encode_workers)
        ]

        self._gpu_thread = threading.Thread(
            target=self._gpu_loop,
            name="successtts-gpu-consumer",
            daemon=True,
        )
        self._gpu_thread.start()

    def _default_prefetch(self, job: DubbingJob) -> Dict[str, Any]:
        if self.engine is not None:
            return self.engine.prepare_cpu_inputs(
                text=job.text,
                spk_audio_prompt=job.spk_audio_prompt,
                emo_audio_prompt=job.emo_audio_prompt,
            )
        self.profile.validate_text(job.text)
        return {"text": job.text}

    def _default_backend(self, job: DubbingJob, prepared: Dict[str, Any]) -> Dict[str, Any]:
        assert self.engine is not None
        raw_segments, timings = self.engine.synthesize_raw_segments(
            job.to_synthesis_params(), preloaded=prepared
        )
        return {
            "segments": raw_segments,
            "sampling_rate": DEFAULT_SAMPLING_RATE,
            "timings": timings,
            "infer_v2_sha256": self.engine.infer_v2_sha256,
        }

    def _default_encode(self, job: DubbingJob, raw_result: Any) -> Tuple[bytes, int, float, Dict[str, Any]]:
        if isinstance(raw_result, SynthesisResult):
            return (
                raw_result.wav_bytes,
                raw_result.sampling_rate,
                raw_result.duration,
                dict(raw_result.save_evidence),
            )

        infer_sha = self.engine.infer_v2_sha256 if self.engine is not None else ""
        sampling_rate = DEFAULT_SAMPLING_RATE
        if isinstance(raw_result, dict):
            segments = raw_result["segments"]
            sampling_rate = int(raw_result.get("sampling_rate", DEFAULT_SAMPLING_RATE))
            infer_sha = raw_result.get("infer_v2_sha256", infer_sha)
        elif isinstance(raw_result, tuple) and len(raw_result) >= 2 and isinstance(raw_result[1], int):
            segments = raw_result[0]
            sampling_rate = int(raw_result[1])
        elif isinstance(raw_result, np.ndarray):
            segments = [raw_result]
        elif isinstance(raw_result, (list, tuple)):
            segments = list(raw_result)
        else:
            segments = [raw_result]

        pcm16, evidence = apply_pre_pcm_peak_limit_v2(
            segments,
            sampling_rate=sampling_rate,
            interval_silence_ms=job.interval_silence_ms,
        )
        if infer_sha:
            evidence["infer_v2_sha256"] = infer_sha
        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=sampling_rate)
        duration = pcm16.shape[0] / float(sampling_rate) if sampling_rate > 0 else 0.0
        return wav_bytes, sampling_rate, duration, evidence

    def _prefetch_task(self, job: DubbingJob, future: "Future[DubbingOutput]", t_submit: float) -> None:
        t0 = time.perf_counter()
        try:
            prepared = self._prefetch_fn(job)
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
            return
        t_prefetch = time.perf_counter() - t0
        self._gpu_queue.put((job, prepared, future, t_submit, t_prefetch))

    def _gpu_loop(self) -> None:
        while True:
            item = self._gpu_queue.get()
            if item is _SENTINEL:
                self._gpu_queue.task_done()
                break

            job, prepared, future, t_submit, t_prefetch = item
            t0 = time.perf_counter()
            try:
                raw_result = self._backend_fn(job, prepared)
            except BaseException as exc:
                if not future.done():
                    future.set_exception(exc)
                self._gpu_queue.task_done()
                continue
            t_gpu = time.perf_counter() - t0
            self._gpu_queue.task_done()
            self._encode_queue.put((job, raw_result, future, t_submit, t_prefetch, t_gpu))

    def _encode_loop(self) -> None:
        while True:
            item = self._encode_queue.get()
            if item is _SENTINEL:
                self._encode_queue.task_done()
                break

            job, raw_result, future, t_submit, t_prefetch, t_gpu = item
            t0 = time.perf_counter()
            try:
                wav_bytes, sr, duration, save_evidence = self._encode_fn(job, raw_result)
                out_path_str: Optional[str] = None
                if job.output_path:
                    out_path = Path(job.output_path)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(wav_bytes)
                    out_path_str = str(out_path)

                t_enc = time.perf_counter() - t0
                timings: Dict[str, float] = {
                    "prefetch_s": t_prefetch,
                    "gpu_s": t_gpu,
                    "encode_s": t_enc,
                    "total_s": time.perf_counter() - t_submit,
                }
                if isinstance(raw_result, dict) and isinstance(raw_result.get("timings"), dict):
                    for k, v in raw_result["timings"].items():
                        timings[k] = float(v)

                output = DubbingOutput(
                    job_id=job.job_id,
                    wav_bytes=wav_bytes,
                    sampling_rate=sr,
                    duration=duration,
                    seed=job.seed,
                    save_evidence=save_evidence,
                    output_path=out_path_str,
                    timings=timings,
                    metadata=dict(job.metadata),
                )
                if not future.done():
                    future.set_result(output)
            except BaseException as exc:
                if not future.done():
                    future.set_exception(exc)
            finally:
                self._encode_queue.task_done()

    def submit(self, job: DubbingJob) -> "Future[DubbingOutput]":
        """Submit a single ``DubbingJob`` asynchronously and return its ``Future``."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("AsyncDubbingPipeline has been shut down.")
            future: Future[DubbingOutput] = Future()
            t_submit = time.perf_counter()
            self._prefetch_executor.submit(self._prefetch_task, job, future, t_submit)
            return future

    def run_batch(self, jobs: Sequence[DubbingJob]) -> List[DubbingOutput]:
        """Submit a batch of jobs concurrently and return outputs in original input order."""
        futures = [self.submit(job) for job in jobs]
        return [f.result() for f in futures]

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully drain queues and stop all worker threads. Idempotent."""
        with self._state_lock:
            if self._shutdown_done:
                return
            self._closed = True
            self._shutdown_done = True

        # Stage 1: finish all prefetches so nothing else will enqueue into _gpu_queue
        self._prefetch_executor.shutdown(wait=wait)

        # Stage 2: signal GPU thread to stop and join it
        self._gpu_queue.put(_SENTINEL)
        if wait:
            self._gpu_thread.join()

        # Stage 3: signal all encode workers to stop and join executor
        for _ in range(self.encode_workers):
            self._encode_queue.put(_SENTINEL)
        self._encode_executor.shutdown(wait=wait)

    def __enter__(self) -> "AsyncDubbingPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(wait=True)
