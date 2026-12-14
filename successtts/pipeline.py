"""Three-stage asynchronous prefetch dubbing pipeline (CPU prefetch -> GPU -> CPU encode)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .batch_executor import SyncBatchExecutor, is_oom_error
from .batching import LengthBucketBatcher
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
_INPUT_VALIDATION_ERRORS = (ValueError, FileNotFoundError, PermissionError, KeyError)
logger = logging.getLogger(__name__)


class PipelineOverloadedError(RuntimeError):
    """Raised when ``AsyncDubbingPipeline`` reaches ``max_pending_jobs``."""


def _extract_warnings_list(source: Any) -> List[str]:
    """Return a fresh list of warning strings from a dict/result object without sharing references."""
    raw: Any = None
    if isinstance(source, dict):
        if isinstance(source.get("frontend_warnings"), (list, tuple)):
            raw = source.get("frontend_warnings")
        elif isinstance(source.get("extra_evidence"), dict) and isinstance(
            source["extra_evidence"].get("frontend_warnings"), (list, tuple)
        ):
            raw = source["extra_evidence"].get("frontend_warnings")
        elif isinstance(source.get("save_evidence"), dict) and isinstance(
            source["save_evidence"].get("frontend_warnings"), (list, tuple)
        ):
            raw = source["save_evidence"].get("frontend_warnings")
    elif isinstance(source, SynthesisResult):
        ev = source.save_evidence
        if isinstance(ev, dict) and isinstance(ev.get("frontend_warnings"), (list, tuple)):
            raw = ev.get("frontend_warnings")
    if not raw:
        return []
    return [str(w) for w in raw]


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
    strict_deterministic: bool = False
    max_mel_tokens: int = 1500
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
            strict_deterministic=self.strict_deterministic,
            max_mel_tokens=self.max_mel_tokens,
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
    frontend_warnings: List[str] = field(default_factory=list)


PrefetchFn = Callable[[DubbingJob], Dict[str, Any]]
BackendFn = Callable[[DubbingJob, Dict[str, Any]], Any]
BackendBatchFn = Callable[[Sequence[Tuple[DubbingJob, Dict[str, Any]]]], Sequence[Any]]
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
        micro_batch_size: Optional[int] = None,
        max_len_ratio: float = 1.5,
        max_pending_jobs: int = 64,
        max_consecutive_gpu_failures: int = 3,
        max_gpu_stall_s: float = 300.0,
        prefetch_fn: Optional[PrefetchFn] = None,
        backend_fn: Optional[BackendFn] = None,
        backend_batch_fn: Optional[BackendBatchFn] = None,
        encode_fn: Optional[EncodeFn] = None,
    ) -> None:
        if engine is None and backend_fn is None and backend_batch_fn is None:
            raise ValueError("Either 'engine', 'backend_fn', or 'backend_batch_fn' must be provided.")
        if max_pending_jobs < 1:
            raise ValueError(f"max_pending_jobs must be >= 1, got {max_pending_jobs}")
        if max_consecutive_gpu_failures < 1:
            raise ValueError(
                f"max_consecutive_gpu_failures must be >= 1, got {max_consecutive_gpu_failures}"
            )
        if max_gpu_stall_s <= 0:
            raise ValueError(f"max_gpu_stall_s must be > 0, got {max_gpu_stall_s}")

        if profile is not None:
            self.profile = get_profile(profile)
        elif engine is not None:
            self.profile = engine.profile
        else:
            self.profile = get_profile("pc_16g")

        self.engine = engine
        self.micro_batch_size = max(
            1, int(micro_batch_size if micro_batch_size is not None else self.profile.micro_batch_size)
        )
        self.max_len_ratio = float(max_len_ratio)
        self._batcher: LengthBucketBatcher[Any] = LengthBucketBatcher(
            max_batch_size=self.micro_batch_size,
            max_len_ratio=self.max_len_ratio,
        )

        self._prefetch_fn = prefetch_fn or self._default_prefetch
        if backend_fn is not None:
            self._backend_fn = backend_fn
        elif engine is not None:
            self._backend_fn = self._default_backend
        else:
            assert backend_batch_fn is not None
            self._backend_fn = lambda job, prepared: backend_batch_fn([(job, prepared)])[0]

        if backend_batch_fn is not None:
            self._backend_batch_fn: Optional[BackendBatchFn] = backend_batch_fn
        elif engine is not None and backend_fn is None:
            self._backend_batch_fn = self._default_backend_batch
        else:
            self._backend_batch_fn = None

        self._encode_fn = encode_fn or self._default_encode
        self.max_pending_jobs = int(max_pending_jobs)
        self.max_consecutive_gpu_failures = int(max_consecutive_gpu_failures)
        self.max_gpu_stall_s = float(max_gpu_stall_s)
        self._batch_executor = SyncBatchExecutor(
            batch_fn=self._backend_batch_fn,
            single_fn=lambda pair: self._backend_fn(pair[0], pair[1]),
            max_batch_size=self.micro_batch_size,
            max_len_ratio=self.max_len_ratio,
            length_fn=self._estimate_item_length,
            compat_key_fn=self._item_compat_key,
            raise_on_device_fault=True,
            release_memory_fn=self._release_gpu_cache_if_available,
        )

        default_prefetch = max(self.profile.prefetch_size, self.micro_batch_size * 2) if self.micro_batch_size > 1 else self.profile.prefetch_size
        self.prefetch_size = max(1, int(prefetch_size if prefetch_size is not None else default_prefetch))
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
        self._gpu_alive = True
        self._fatal_error: Optional[Exception] = None
        self._consecutive_gpu_failures: int = 0
        self._oom_events: int = 0
        self._last_gpu_error: Optional[Exception] = None
        self._last_completed_at: Optional[float] = None
        self._inflight_started_at: Optional[float] = None
        self._in_flight_futures: Set["Future[DubbingOutput]"] = set()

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

    @property
    def is_gpu_alive(self) -> bool:
        """Return True if the dedicated GPU consumer thread is healthy and alive."""
        with self._state_lock:
            return self._gpu_alive and self._gpu_thread.is_alive()

    @property
    def consecutive_gpu_failures(self) -> int:
        """Return the current count of consecutive GPU/engine runtime failures."""
        with self._state_lock:
            return self._consecutive_gpu_failures

    @property
    def oom_events(self) -> int:
        """Return the cumulative count of OOM errors (tracked separately from GPU faults)."""
        with self._state_lock:
            return self._oom_events

    @property
    def last_completed_at(self) -> Optional[float]:
        """Return the monotonic timestamp of the last completed GPU job, or None."""
        with self._state_lock:
            return self._last_completed_at

    @property
    def inflight_started_at(self) -> Optional[float]:
        """Return the monotonic start timestamp of the currently executing GPU job/batch, or None."""
        with self._state_lock:
            return self._inflight_started_at

    @property
    def gpu_inflight_s(self) -> Optional[float]:
        """Return elapsed seconds for the currently executing GPU job/batch, or None if idle."""
        with self._state_lock:
            if self._inflight_started_at is None:
                return None
            return max(0.0, time.monotonic() - self._inflight_started_at)

    @property
    def pending_jobs(self) -> int:
        """Return the current number of in-flight / pending jobs."""
        with self._state_lock:
            return len(self._in_flight_futures)

    @property
    def batch_executor(self) -> SyncBatchExecutor:
        """Return the underlying ``SyncBatchExecutor`` owned by the GPU consumer thread."""
        return self._batch_executor

    @property
    def is_healthy(self) -> bool:
        """Return True when the GPU consumer thread is alive, not stalled, and failures are below threshold."""
        with self._state_lock:
            if not (self._gpu_alive and self._gpu_thread.is_alive()):
                return False
            if self._batch_executor.device_faulted:
                return False
            if (
                self._inflight_started_at is not None
                and (time.monotonic() - self._inflight_started_at) > self.max_gpu_stall_s
            ):
                return False
            return self._consecutive_gpu_failures < self.max_consecutive_gpu_failures

    @property
    def unhealthy_reason(self) -> Optional[str]:
        """Return a diagnostic reason when ``is_healthy`` is False, or None if healthy."""
        with self._state_lock:
            if not (self._gpu_alive and self._gpu_thread.is_alive()):
                return str(self._fatal_error or "GPU consumer thread is not alive")
            if self._batch_executor.device_faulted:
                return str(self._batch_executor.fatal_error or "GPU device faulted")
            if (
                self._inflight_started_at is not None
                and (time.monotonic() - self._inflight_started_at) > self.max_gpu_stall_s
            ):
                return "gpu_stalled"
            if self._consecutive_gpu_failures >= self.max_consecutive_gpu_failures:
                detail = f": {self._last_gpu_error}" if self._last_gpu_error is not None else ""
                return (
                    f"consecutive_gpu_failures={self._consecutive_gpu_failures} "
                    f"reached threshold {self.max_consecutive_gpu_failures}{detail}"
                )
            return None

    @property
    def fatal_error(self) -> Optional[Exception]:
        """Return the unrecoverable exception that terminated the GPU consumer thread, if any."""
        with self._state_lock:
            return self._fatal_error

    def _record_gpu_success(self) -> None:
        with self._state_lock:
            self._consecutive_gpu_failures = 0
            self._last_gpu_error = None
            self._last_completed_at = time.monotonic()

    def _record_gpu_failure(self, exc: Exception) -> None:
        if isinstance(exc, _INPUT_VALIDATION_ERRORS):
            return
        if is_oom_error(exc):
            with self._state_lock:
                self._oom_events += 1
            return
        with self._state_lock:
            self._consecutive_gpu_failures += 1
            self._last_gpu_error = exc

    @staticmethod
    def _release_gpu_cache_if_available() -> None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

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
        extra_ev: Dict[str, Any] = {}
        raw_segments, timings = self.engine.synthesize_raw_segments(
            job.to_synthesis_params(), preloaded=prepared, evidence_out=extra_ev
        )
        return {
            "segments": raw_segments,
            "sampling_rate": DEFAULT_SAMPLING_RATE,
            "timings": timings,
            "infer_v2_sha256": self.engine.infer_v2_sha256,
            "extra_evidence": extra_ev,
        }

    def _default_backend_batch(
        self,
        batch_items: Sequence[Tuple[DubbingJob, Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        assert self.engine is not None
        prepared_batch = [(job.to_synthesis_params(), prepared) for job, prepared in batch_items]
        extra_evs: List[Dict[str, Any]] = []
        raw_results = self.engine.synthesize_raw_segments_batch(
            prepared_batch, max_batch_size=self.micro_batch_size, evidences_out=extra_evs
        )
        return [
            {
                "segments": raw_segments,
                "sampling_rate": DEFAULT_SAMPLING_RATE,
                "timings": timings,
                "infer_v2_sha256": self.engine.infer_v2_sha256,
                "extra_evidence": extra_evs[idx] if idx < len(extra_evs) else {},
            }
            for idx, (raw_segments, timings) in enumerate(raw_results)
        ]

    @staticmethod
    def _estimate_item_length(entry: Tuple[Any, ...]) -> int:
        job, prepared, *_ = entry
        tokens = prepared.get("text_tokens") if isinstance(prepared, dict) else None
        if isinstance(tokens, (list, tuple)):
            return max(1, len(tokens))
        text = prepared.get("text") if isinstance(prepared, dict) else None
        return max(1, len(text or job.text))

    @staticmethod
    def _item_compat_key(entry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        job = entry[0]
        if job.strict_deterministic:
            return ("strict", id(job))
        return (job.num_beams, job.cfg_rate, job.repetition_penalty, job.diffusion_steps, job.max_mel_tokens)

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
        extra_evidence: Dict[str, Any] = {}
        if isinstance(raw_result, dict):
            segments = raw_result["segments"]
            sampling_rate = int(raw_result.get("sampling_rate", DEFAULT_SAMPLING_RATE))
            infer_sha = raw_result.get("infer_v2_sha256", infer_sha)
            if isinstance(raw_result.get("extra_evidence"), dict):
                extra_evidence = dict(raw_result["extra_evidence"])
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
        if extra_evidence:
            evidence.update(extra_evidence)
        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=sampling_rate)
        duration = pcm16.shape[0] / float(sampling_rate) if sampling_rate > 0 else 0.0
        return wav_bytes, sampling_rate, duration, evidence

    def _prefetch_task(self, job: DubbingJob, future: "Future[DubbingOutput]", t_submit: float) -> None:
        t0 = time.perf_counter()
        try:
            prepared = self._prefetch_fn(job)
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
            return
        t_prefetch = time.perf_counter() - t0
        with self._state_lock:
            gpu_alive = self._gpu_alive
            fatal_err = self._fatal_error
        if not gpu_alive:
            if not future.done():
                future.set_exception(
                    fatal_err if fatal_err is not None else RuntimeError("GPU consumer thread is not alive.")
                )
            return
        self._gpu_queue.put((job, prepared, future, t_submit, t_prefetch))

    def _run_single_gpu_item(self, entry: Tuple[DubbingJob, Dict[str, Any], "Future[DubbingOutput]", float, float]) -> None:
        job, prepared, future, t_submit, t_prefetch = entry
        t0 = time.perf_counter()
        with self._state_lock:
            self._inflight_started_at = time.monotonic()
        try:
            exec_results = self._batch_executor.execute([(job, prepared)])
        finally:
            with self._state_lock:
                self._inflight_started_at = None
        item_res = exec_results[0]
        if not item_res.ok:
            err = item_res.error if item_res.error is not None else RuntimeError("GPU execution failed")
            self._record_gpu_failure(err)
            if not future.done():
                future.set_exception(err)
            self._gpu_queue.task_done()
            return
        self._record_gpu_success()
        t_gpu = time.perf_counter() - t0
        prepared_warnings = _extract_warnings_list(prepared)
        self._gpu_queue.task_done()
        self._encode_queue.put((job, item_res.result, prepared_warnings, future, t_submit, t_prefetch, t_gpu))

    def _fail_all_pending_futures(
        self,
        exc: Exception,
        pending: List[Tuple[DubbingJob, Dict[str, Any], "Future[DubbingOutput]", float, float]],
    ) -> None:
        for entry in pending:
            fut = entry[2]
            if not fut.done():
                fut.set_exception(exc)
            try:
                self._gpu_queue.task_done()
            except ValueError:
                pass
        pending.clear()

        while True:
            try:
                queued = self._gpu_queue.get_nowait()
            except queue.Empty:
                break
            if queued is not _SENTINEL:
                fut = queued[2]
                if not fut.done():
                    fut.set_exception(exc)
            try:
                self._gpu_queue.task_done()
            except ValueError:
                pass

        with self._state_lock:
            remaining = list(self._in_flight_futures)
        for fut in remaining:
            if not fut.done():
                fut.set_exception(exc)

    def _gpu_loop(self) -> None:
        pending: List[Tuple[DubbingJob, Dict[str, Any], "Future[DubbingOutput]", float, float]] = []
        try:
            self._gpu_loop_inner(pending)
        except Exception as exc:
            logger.exception("Fatal unrecoverable error in GPU consumer thread; marking pipeline unhealthy.")
            with self._state_lock:
                self._gpu_alive = False
                self._fatal_error = exc
            self._fail_all_pending_futures(exc, pending)

    def _gpu_loop_inner(
        self,
        pending: List[Tuple[DubbingJob, Dict[str, Any], "Future[DubbingOutput]", float, float]],
    ) -> None:
        if self.micro_batch_size <= 1 or self._backend_batch_fn is None:
            while True:
                item = self._gpu_queue.get()
                if item is _SENTINEL:
                    self._gpu_queue.task_done()
                    break
                self._run_single_gpu_item(item)
            return

        saw_sentinel = False
        max_buffer = max(self.micro_batch_size * 2, self.prefetch_size)

        while True:
            if not pending:
                if saw_sentinel:
                    break
                item = self._gpu_queue.get()
                if item is _SENTINEL:
                    self._gpu_queue.task_done()
                    break
                pending.append(item)

            # Non-blocking harvest of ready items from Stage 1 prefetch queue
            while not saw_sentinel and len(pending) < max_buffer:
                try:
                    nxt = self._gpu_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is _SENTINEL:
                    self._gpu_queue.task_done()
                    saw_sentinel = True
                    break
                pending.append(nxt)

            self._batcher.max_batch_size = self._batch_executor.effective_batch_size
            batch = self._batcher.pop_compatible_batch(
                pending,
                length_fn=self._estimate_item_length,
                compat_key_fn=self._item_compat_key,
            )
            if len(batch) == 1:
                self._run_single_gpu_item(batch[0])
                continue

            t0 = time.perf_counter()
            batch_inputs = [(entry[0], entry[1]) for entry in batch]
            with self._state_lock:
                self._inflight_started_at = time.monotonic()
            try:
                exec_results = self._batch_executor.execute(batch_inputs)
            finally:
                with self._state_lock:
                    self._inflight_started_at = None
            t_gpu = (time.perf_counter() - t0) / float(len(batch))
            for entry, item_res in zip(batch, exec_results):
                job, prepared, future, t_submit, t_prefetch = entry
                if not item_res.ok:
                    err = item_res.error if item_res.error is not None else RuntimeError("GPU execution failed")
                    self._record_gpu_failure(err)
                    if not future.done():
                        future.set_exception(err)
                    self._gpu_queue.task_done()
                    continue
                self._record_gpu_success()
                prepared_warnings = _extract_warnings_list(prepared)
                self._gpu_queue.task_done()
                self._encode_queue.put((job, item_res.result, prepared_warnings, future, t_submit, t_prefetch, t_gpu))

    def _encode_loop(self) -> None:
        while True:
            item = self._encode_queue.get()
            if item is _SENTINEL:
                self._encode_queue.task_done()
                break

            job, raw_result, prepared_warnings, future, t_submit, t_prefetch, t_gpu = item
            t0 = time.perf_counter()
            try:
                wav_bytes, sr, duration, save_evidence = self._encode_fn(job, raw_result)
                save_evidence = dict(save_evidence or {})
                frontend_warnings = _extract_warnings_list(save_evidence)
                if not frontend_warnings:
                    frontend_warnings = _extract_warnings_list(raw_result)
                if not frontend_warnings and prepared_warnings:
                    frontend_warnings = list(prepared_warnings)
                save_evidence["frontend_warnings"] = list(frontend_warnings)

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
                    frontend_warnings=list(frontend_warnings),
                )
                if not future.done():
                    future.set_result(output)
            except Exception as exc:
                if not future.done():
                    future.set_exception(exc)
            finally:
                self._encode_queue.task_done()

    def submit_batch(self, jobs: Sequence[DubbingJob]) -> List["Future[DubbingOutput]"]:
        """Atomically reserve capacity for ``jobs`` and submit them all, or raise ``PipelineOverloadedError``.

        Checks ``pending_jobs + len(jobs) <= max_pending_jobs`` under ``_state_lock`` before
        enqueuing any job so an overloaded batch leaves zero partial/orphaned jobs running.
        """
        job_list = list(jobs)
        if not job_list:
            return []
        with self._state_lock:
            if self._closed:
                raise RuntimeError("AsyncDubbingPipeline has been shut down.")
            if not self._gpu_alive:
                raise RuntimeError(
                    f"AsyncDubbingPipeline GPU consumer thread is not alive: {self._fatal_error}"
                )
            pending = len(self._in_flight_futures)
            if pending + len(job_list) > self.max_pending_jobs:
                raise PipelineOverloadedError(
                    f"Pipeline overloaded: {pending} pending + {len(job_list)} requested "
                    f"exceeds max_pending_jobs={self.max_pending_jobs}."
                )
            futures: List[Future[DubbingOutput]] = []
            t_submit = time.perf_counter()
            for job in job_list:
                future: Future[DubbingOutput] = Future()
                self._in_flight_futures.add(future)

                def _cleanup(f: "Future[DubbingOutput]") -> None:
                    with self._state_lock:
                        self._in_flight_futures.discard(f)

                future.add_done_callback(_cleanup)
                self._prefetch_executor.submit(self._prefetch_task, job, future, t_submit)
                futures.append(future)
            return futures

    def submit(self, job: DubbingJob) -> "Future[DubbingOutput]":
        """Submit a single ``DubbingJob`` asynchronously and return its ``Future``."""
        return self.submit_batch([job])[0]

    def run_batch(
        self,
        jobs: Sequence[DubbingJob],
        return_exceptions: bool = False,
    ) -> List[Union[DubbingOutput, Exception]]:
        """Submit a batch of jobs atomically and return outputs in original input order.

        When ``return_exceptions=True``, per-item failures are returned as ``Exception``
        instances in their original slots instead of raising on the first failure and
        discarding completed sibling results.
        """
        futures = self.submit_batch(jobs)
        if not return_exceptions:
            return [f.result() for f in futures]
        results: List[Union[DubbingOutput, Exception]] = []
        for f in futures:
            try:
                results.append(f.result())
            except Exception as exc:
                results.append(exc)
        return results

    def shutdown(self, wait: bool = True) -> None:
        """Gracefully drain queues and stop all worker threads. Idempotent."""
        with self._state_lock:
            if self._shutdown_done:
                return
            self._closed = True
            self._shutdown_done = True
            gpu_alive = self._gpu_alive

        # Stage 1: finish all prefetches so nothing else will enqueue into _gpu_queue
        self._prefetch_executor.shutdown(wait=wait)

        # Stage 2: signal GPU thread to stop and join it (avoid blocking if GPU thread already crashed)
        if gpu_alive and self._gpu_thread.is_alive():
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
