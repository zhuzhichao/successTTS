"""Single-thread synchronous micro-batch executor with OOM backoff and dynamic mel-token guard.

Threading / Ownership Model
---------------------------
``SyncBatchExecutor`` is designed for **strict single-thread GPU ownership**.
A single dedicated caller thread (e.g., ``batch_worker.py``'s main GPU loop or
``AsyncDubbingPipeline``'s GPU consumer thread) must own and invoke a given
``SyncBatchExecutor`` instance exclusively. No internal locks are held across
GPU calls, and concurrent ``execute()`` calls from multiple threads are not
supported.

Error Separation Policy
-----------------------
1. **OOM errors** (``SuccessTTSOOMError``, ``torch.OutOfMemoryError``, or
   CUDA/ROCm ``"out of memory"`` ``RuntimeError``):
   - Exit the ``except`` block cleanly *before* running ``gc.collect()`` and
     ``torch.cuda.empty_cache()`` so the exception traceback does not pin batch
     GPU tensors in memory.
   - Step down ``effective_batch_size`` (e.g. ``4 -> 2 -> 1``) and hold for
     ``oom_backoff_hold_batches`` successful batches before probing back up.
   - Replay *only* the failed sub-batch at ``B=1`` (setting
     ``fallback_replayed=True``). If already at ``B=1``, stop retrying and
     record ``BatchItemResult(ok=False, error=exc)``.
2. **Non-OOM fatal device faults** (e.g. ``HSA_STATUS_ERROR``,
   ``device-side assert``, ``CUDA error``, ``HIP error``,
   ``illegal memory access``):
   - Mark ``executor.device_faulted = True`` and record ``executor.fatal_error``.
   - Do **not** retry; fail the affected batch and any remaining unexecuted
     items cleanly (or re-raise when ``raise_on_device_fault=True``).
3. **Per-item input / value errors** (e.g. ``ValueError``, ``FileNotFoundError``):
   - Isolate to the offending item without marking the device faulted and
     without lowering ``effective_batch_size``.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .batching import LengthBucketBatcher
from .engine import SuccessTTSOOMError, SynthesisParams

logger = logging.getLogger(__name__)

_DEVICE_FAULT_MARKERS: Tuple[str, ...] = (
    "hsa_status_error",
    "device-side assert",
    "cuda error",
    "hip error",
    "rocm error",
    "illegal memory access",
    "an illegal instruction",
    "uncorrectable ecc",
    "unspecified launch failure",
    "memory access fault",
    "gpu hang",
)


class SuccessTTSDeviceFaultError(RuntimeError):
    """Raised or recorded when the accelerator enters an unrecoverable device-fault state."""


def is_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a CUDA/ROCm/accelerator OOM error."""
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


def is_device_fault_error(exc: BaseException) -> bool:
    """Return True if ``exc`` indicates a non-OOM fatal GPU/accelerator fault."""
    if is_oom_error(exc):
        return False
    if isinstance(exc, SuccessTTSDeviceFaultError):
        return True
    try:
        import torch  # type: ignore

        accel_err = getattr(torch, "AcceleratorError", None)
        if accel_err is not None and isinstance(exc, accel_err):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return any(marker in msg for marker in _DEVICE_FAULT_MARKERS)


def is_input_error(exc: BaseException) -> bool:
    """Return True if ``exc`` is a per-item input/validation error."""
    if is_oom_error(exc) or is_device_fault_error(exc):
        return False
    return isinstance(
        exc,
        (
            ValueError,
            TypeError,
            KeyError,
            FileNotFoundError,
            IsADirectoryError,
            PermissionError,
            OSError,
        ),
    )


def _default_length_fn(item: Any) -> int:
    """Extract processed text length from common item representations."""
    if isinstance(item, tuple) and len(item) == 2:
        primary, preloaded = item
        if isinstance(preloaded, dict):
            if "processed_text" in preloaded and preloaded["processed_text"] is not None:
                return len(str(preloaded["processed_text"]))
            if "text" in preloaded and preloaded["text"] is not None:
                return len(str(preloaded["text"]))
        return _default_length_fn(primary)
    if isinstance(item, dict):
        if "processed_text" in item and item["processed_text"] is not None:
            return len(str(item["processed_text"]))
        if "text" in item and item["text"] is not None:
            return len(str(item["text"]))
    if hasattr(item, "processed_text") and getattr(item, "processed_text") is not None:
        return len(str(getattr(item, "processed_text")))
    if hasattr(item, "text") and getattr(item, "text") is not None:
        return len(str(getattr(item, "text")))
    return len(str(item))


def _get_max_mel_tokens(item: Any) -> Optional[int]:
    """Read ``max_mel_tokens`` from an item (or ``(item, preloaded)`` tuple) if present."""
    if isinstance(item, tuple) and len(item) == 2:
        return _get_max_mel_tokens(item[0])
    if isinstance(item, dict):
        val = item.get("max_mel_tokens")
        return int(val) if val is not None else None
    val = getattr(item, "max_mel_tokens", None)
    return int(val) if val is not None else None


def _with_max_mel_tokens(item: Any, new_cap: int) -> Any:
    """Return a shallow copy of ``item`` with ``max_mel_tokens`` set to ``new_cap``."""
    cap = int(new_cap)
    if isinstance(item, tuple) and len(item) == 2:
        return (_with_max_mel_tokens(item[0], cap), item[1])
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        if any(f.name == "max_mel_tokens" for f in dataclasses.fields(item)):
            return dataclasses.replace(item, max_mel_tokens=cap)
        return item
    if isinstance(item, dict):
        updated = dict(item)
        updated["max_mel_tokens"] = cap
        return updated
    if hasattr(item, "max_mel_tokens"):
        cloned = copy.copy(item)
        setattr(cloned, "max_mel_tokens", cap)
        return cloned
    return item


def _result_hit_max_mel_tokens(result: Any) -> bool:
    """Inspect a synthesis result to determine whether ``hit_max_mel_tokens`` was triggered."""
    if result is None:
        return False
    if hasattr(result, "hit_max_mel_tokens"):
        if bool(getattr(result, "hit_max_mel_tokens")):
            return True
    save_ev = getattr(result, "save_evidence", None)
    if isinstance(save_ev, dict) and bool(save_ev.get("hit_max_mel_tokens", False)):
        return True
    if isinstance(result, dict):
        if bool(result.get("hit_max_mel_tokens", False)):
            return True
        ev = result.get("save_evidence")
        if isinstance(ev, dict) and bool(ev.get("hit_max_mel_tokens", False)):
            return True
        extra = result.get("extra_evidence")
        if isinstance(extra, dict) and bool(extra.get("hit_max_mel_tokens", False)):
            return True
    if isinstance(result, tuple):
        for elem in reversed(result):
            if isinstance(elem, dict) and "hit_max_mel_tokens" in elem:
                return bool(elem["hit_max_mel_tokens"])
    return False


def _default_release_memory() -> None:
    """Run Python GC and release cached CUDA/ROCm memory when available."""
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass
class BatchItemResult:
    """Per-item execution outcome returned by ``SyncBatchExecutor.execute``."""

    index: int
    ok: bool
    result: Optional[Any] = None
    error: Optional[Exception] = None
    batch_size_used: int = 1
    fallback_replayed: bool = False
    hit_max_steps_retried: bool = False


class SyncBatchExecutor:
    """Synchronous single-thread micro-batch executor with OOM backoff and dynamic mel-token guard.

    Parameters
    ----------
    engine:
        Optional ``SuccessTTSEngine`` (or duck-typed equivalent with
        ``synthesize`` and ``synthesize_batch``).
    batch_fn:
        Optional callable ``(Sequence[item]) -> Sequence[result]`` overriding
        ``engine.synthesize_batch``. Useful for unit testing or raw-segment execution.
    single_fn:
        Optional callable ``(item) -> result`` overriding ``engine.synthesize``.
    max_batch_size:
        Upper bound on micro-batch size (default ``4``).
    max_len_ratio:
        Maximum ``max_len / max(1, min_len)`` ratio within a length bucket (default ``1.5``).
    enable_dynamic_max_mel_tokens:
        Opt-in dynamic per-batch ``max_mel_tokens`` estimation (default ``False``).
        When enabled, any item that hits a dynamically lowered cap is automatically
        retried at ``B=1`` with its original full ``max_mel_tokens``.
    dynamic_mel_tokens_per_char:
        Multiplier used to estimate mel tokens from processed text length (default ``14.0``).
    dynamic_mel_tokens_floor:
        Minimum dynamically estimated ``max_mel_tokens`` (default ``240``).
    dynamic_mel_tokens_headroom:
        Additive safety headroom in mel tokens (default ``120``).
    oom_backoff_hold_batches:
        Number of successful batches to hold at a stepped-down ``effective_batch_size``
        before probing back up (default ``8``).
    length_fn:
        Optional default length extractor for bucketing.
    compat_key_fn:
        Optional default compatibility-key extractor for bucketing.
    raise_on_device_fault:
        If ``True``, re-raise fatal device faults instead of returning failed
        ``BatchItemResult`` entries (default ``False``).
    release_memory_fn:
        Optional memory-release hook (defaults to ``gc.collect()`` +
        ``torch.cuda.empty_cache()`` when available).
    """

    def __init__(
        self,
        engine: Optional[Any] = None,
        *,
        batch_fn: Optional[Callable[[Sequence[Any]], Sequence[Any]]] = None,
        single_fn: Optional[Callable[[Any], Any]] = None,
        max_batch_size: int = 4,
        max_len_ratio: float = 1.5,
        enable_dynamic_max_mel_tokens: bool = False,
        dynamic_mel_tokens_per_char: float = 14.0,
        dynamic_mel_tokens_floor: int = 240,
        dynamic_mel_tokens_headroom: int = 120,
        oom_backoff_hold_batches: int = 8,
        length_fn: Optional[Callable[[Any], int]] = None,
        compat_key_fn: Optional[Callable[[Any], Any]] = None,
        raise_on_device_fault: bool = False,
        release_memory_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        if engine is None and batch_fn is None and single_fn is None:
            raise ValueError("One of 'engine', 'batch_fn', or 'single_fn' must be provided.")
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if max_len_ratio < 1.0:
            raise ValueError(f"max_len_ratio must be >= 1.0, got {max_len_ratio}")
        if dynamic_mel_tokens_per_char <= 0:
            raise ValueError(f"dynamic_mel_tokens_per_char must be > 0, got {dynamic_mel_tokens_per_char}")
        if dynamic_mel_tokens_floor < 1:
            raise ValueError(f"dynamic_mel_tokens_floor must be >= 1, got {dynamic_mel_tokens_floor}")
        if dynamic_mel_tokens_headroom < 0:
            raise ValueError(f"dynamic_mel_tokens_headroom must be >= 0, got {dynamic_mel_tokens_headroom}")
        if oom_backoff_hold_batches < 0:
            raise ValueError(f"oom_backoff_hold_batches must be >= 0, got {oom_backoff_hold_batches}")

        self.engine = engine
        self.max_batch_size = int(max_batch_size)
        self.max_len_ratio = float(max_len_ratio)
        self.enable_dynamic_max_mel_tokens = bool(enable_dynamic_max_mel_tokens)
        self.dynamic_mel_tokens_per_char = float(dynamic_mel_tokens_per_char)
        self.dynamic_mel_tokens_floor = int(dynamic_mel_tokens_floor)
        self.dynamic_mel_tokens_headroom = int(dynamic_mel_tokens_headroom)
        self.oom_backoff_hold_batches = int(oom_backoff_hold_batches)
        self.length_fn = length_fn or _default_length_fn
        self.compat_key_fn = compat_key_fn
        self.raise_on_device_fault = bool(raise_on_device_fault)
        self._release_memory = release_memory_fn or _default_release_memory

        if single_fn is not None:
            self._single_fn = single_fn
        elif engine is not None:
            self._single_fn = self._engine_single
        else:
            assert batch_fn is not None
            self._single_fn = lambda item: list(batch_fn([item]))[0]

        if batch_fn is not None:
            self._batch_fn = batch_fn
        elif engine is not None:
            self._batch_fn = self._engine_batch
        else:
            self._batch_fn = lambda batch: [self._single_fn(it) for it in batch]

        self._effective_batch_size: int = self.max_batch_size
        self._oom_hold_remaining: int = 0
        self.device_faulted: bool = False
        self.fatal_error: Optional[Exception] = None

        # Operational counters
        self.oom_count: int = 0
        self.fallback_replay_count: int = 0
        self.hit_max_steps_retry_count: int = 0

    @property
    def effective_batch_size(self) -> int:
        """Current micro-batch size cap after any active OOM backoff."""
        return self._effective_batch_size

    @property
    def oom_hold_remaining(self) -> int:
        """Successful batches remaining before probing ``effective_batch_size`` upward."""
        return self._oom_hold_remaining

    def _engine_single(self, item: Any) -> Any:
        assert self.engine is not None
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], SynthesisParams):
            return self.engine.synthesize(item[0], preloaded=item[1])
        return self.engine.synthesize(item)

    def _engine_batch(self, items: Sequence[Any]) -> List[Any]:
        assert self.engine is not None
        return list(self.engine.synthesize_batch(items, max_batch_size=len(items)))

    def estimate_max_mel_tokens(self, text_len: int, original_max_mel_tokens: int) -> int:
        """Compute a generous dynamic ``max_mel_tokens`` cap bounded by ``original_max_mel_tokens``."""
        est = max(
            self.dynamic_mel_tokens_floor,
            int(math.ceil(max(0, int(text_len)) * self.dynamic_mel_tokens_per_char))
            + self.dynamic_mel_tokens_headroom,
        )
        return min(int(original_max_mel_tokens), est)

    def _on_oom_step_down(self) -> None:
        """Step down ``effective_batch_size`` (e.g. 4 -> 2 -> 1) and arm hold window."""
        self.oom_count += 1
        if self._effective_batch_size > 1:
            new_bsz = max(1, self._effective_batch_size // 2)
            logger.warning(
                "SyncBatchExecutor OOM backoff: stepping effective_batch_size %d -> %d (hold=%d batches)",
                self._effective_batch_size,
                new_bsz,
                self.oom_backoff_hold_batches,
            )
            self._effective_batch_size = new_bsz
        self._oom_hold_remaining = self.oom_backoff_hold_batches

    def _on_batch_success(self) -> None:
        """Advance OOM backoff hold window and probe ``effective_batch_size`` back up when ready."""
        if self._effective_batch_size >= self.max_batch_size:
            return
        if self._oom_hold_remaining > 0:
            self._oom_hold_remaining -= 1
        if self._oom_hold_remaining == 0 and self._effective_batch_size < self.max_batch_size:
            probed = min(self.max_batch_size, self._effective_batch_size * 2)
            logger.info(
                "SyncBatchExecutor OOM backoff hold elapsed: probing effective_batch_size %d -> %d",
                self._effective_batch_size,
                probed,
            )
            self._effective_batch_size = probed
            if self._effective_batch_size < self.max_batch_size:
                self._oom_hold_remaining = self.oom_backoff_hold_batches

    def _mark_device_fault(self, exc: Exception) -> None:
        self.device_faulted = True
        self.fatal_error = exc
        logger.error("SyncBatchExecutor fatal device fault (no retry): %s", exc)

    def _prepare_dynamic_caps(
        self,
        entries: Sequence[Tuple[int, Any, int]],
    ) -> Tuple[List[Any], List[bool]]:
        """Apply dynamic ``max_mel_tokens`` to a bucket if enabled.

        Returns ``(exec_items, was_lowered_flags)``. All items in the bucket share
        at least the maximum dynamic estimate of the bucket (capped per item by its
        own original ``max_mel_tokens``) so shorter rows never truncate longer peers.
        """
        if not self.enable_dynamic_max_mel_tokens:
            return [item for _, item, _ in entries], [False] * len(entries)

        orig_caps = [_get_max_mel_tokens(item) for _, item, _ in entries]
        if all(cap is None for cap in orig_caps):
            return [item for _, item, _ in entries], [False] * len(entries)

        bucket_est = max(
            max(
                self.dynamic_mel_tokens_floor,
                int(math.ceil(max(0, length) * self.dynamic_mel_tokens_per_char))
                + self.dynamic_mel_tokens_headroom,
            )
            for _, _, length in entries
        )

        exec_items: List[Any] = []
        was_lowered: List[bool] = []
        for (_, item, _), orig_cap in zip(entries, orig_caps):
            if orig_cap is None:
                exec_items.append(item)
                was_lowered.append(False)
                continue
            eff_cap = min(orig_cap, bucket_est)
            if eff_cap < orig_cap:
                exec_items.append(_with_max_mel_tokens(item, eff_cap))
                was_lowered.append(True)
            else:
                exec_items.append(item)
                was_lowered.append(False)
        return exec_items, was_lowered

    def _execute_single_entry(
        self,
        orig_index: int,
        orig_item: Any,
        text_len: int,
        *,
        fallback_replayed: bool,
        allow_dynamic_cap: bool,
    ) -> BatchItemResult:
        """Execute a single item at ``B=1`` with OOM / device-fault / dynamic-cap handling."""
        exec_item = orig_item
        was_lowered = False
        if allow_dynamic_cap and self.enable_dynamic_max_mel_tokens:
            orig_cap = _get_max_mel_tokens(orig_item)
            if orig_cap is not None:
                eff_cap = self.estimate_max_mel_tokens(text_len, orig_cap)
                if eff_cap < orig_cap:
                    exec_item = _with_max_mel_tokens(orig_item, eff_cap)
                    was_lowered = True

        oom_exc: Optional[Exception] = None
        fault_exc: Optional[Exception] = None
        other_exc: Optional[Exception] = None
        result: Any = None

        try:
            result = self._single_fn(exec_item)
        except Exception as exc:
            if is_oom_error(exc):
                oom_exc = exc
            elif is_device_fault_error(exc):
                fault_exc = exc
            else:
                other_exc = exc

        if oom_exc is not None:
            # Exited except block: clear traceback before GC/empty_cache to drop GPU tensor refs.
            oom_exc.__traceback__ = None
            self._release_memory()
            self._on_oom_step_down()
            return BatchItemResult(
                index=orig_index,
                ok=False,
                result=None,
                error=oom_exc,
                batch_size_used=1,
                fallback_replayed=fallback_replayed,
                hit_max_steps_retried=False,
            )

        if fault_exc is not None:
            self._mark_device_fault(fault_exc)
            return BatchItemResult(
                index=orig_index,
                ok=False,
                result=None,
                error=fault_exc,
                batch_size_used=1,
                fallback_replayed=fallback_replayed,
                hit_max_steps_retried=False,
            )

        if other_exc is not None:
            return BatchItemResult(
                index=orig_index,
                ok=False,
                result=None,
                error=other_exc,
                batch_size_used=1,
                fallback_replayed=fallback_replayed,
                hit_max_steps_retried=False,
            )

        if was_lowered and _result_hit_max_mel_tokens(result):
            return self._retry_full_cap_single(
                orig_index=orig_index,
                orig_item=orig_item,
                fallback_replayed=fallback_replayed,
            )

        return BatchItemResult(
            index=orig_index,
            ok=True,
            result=result,
            error=None,
            batch_size_used=1,
            fallback_replayed=fallback_replayed,
            hit_max_steps_retried=False,
        )

    def _retry_full_cap_single(
        self,
        orig_index: int,
        orig_item: Any,
        *,
        fallback_replayed: bool,
    ) -> BatchItemResult:
        """Retry a single item at ``B=1`` with its original full ``max_mel_tokens``."""
        self.hit_max_steps_retry_count += 1
        logger.info(
            "SyncBatchExecutor item %d hit dynamically lowered max_mel_tokens; retrying at B=1 with full cap",
            orig_index,
        )
        oom_exc: Optional[Exception] = None
        fault_exc: Optional[Exception] = None
        other_exc: Optional[Exception] = None
        retry_res: Any = None

        try:
            retry_res = self._single_fn(orig_item)
        except Exception as exc:
            if is_oom_error(exc):
                oom_exc = exc
            elif is_device_fault_error(exc):
                fault_exc = exc
            else:
                other_exc = exc

        if oom_exc is not None:
            oom_exc.__traceback__ = None
            self._release_memory()
            self._on_oom_step_down()
            return BatchItemResult(
                index=orig_index,
                ok=False,
                result=None,
                error=oom_exc,
                batch_size_used=1,
                fallback_replayed=fallback_replayed,
                hit_max_steps_retried=True,
            )

        if fault_exc is not None:
            self._mark_device_fault(fault_exc)
            return BatchItemResult(
                index=orig_index,
                ok=False,
                result=None,
                error=fault_exc,
                batch_size_used=1,
                fallback_replayed=fallback_replayed,
                hit_max_steps_retried=True,
            )

        if other_exc is not None:
            return BatchItemResult(
                index=orig_index,
                ok=False,
                result=None,
                error=other_exc,
                batch_size_used=1,
                fallback_replayed=fallback_replayed,
                hit_max_steps_retried=True,
            )

        # If retry_res STILL has hit_max_mel_tokens=True at full cap, preserve it untouched
        # so the platform layer rejects truncated audio.
        return BatchItemResult(
            index=orig_index,
            ok=True,
            result=retry_res,
            error=None,
            batch_size_used=1,
            fallback_replayed=fallback_replayed,
            hit_max_steps_retried=True,
        )

    def _sort_pending(
        self,
        items: Sequence[Any],
        length_fn: Callable[[Any], int],
        compat_key_fn: Optional[Callable[[Any], Any]],
    ) -> List[Tuple[int, Any, int, int]]:
        """Build a stable length-sorted work list ``[(orig_idx, item, length, group_id), ...]``."""
        if compat_key_fn is None:
            entries = [(idx, item, max(0, int(length_fn(item))), 0) for idx, item in enumerate(items)]
            entries.sort(key=lambda e: (e[2], e[0]))
            return entries

        group_ids: Dict[Any, int] = {}
        entries = []
        for idx, item in enumerate(items):
            key = compat_key_fn(item)
            if key not in group_ids:
                group_ids[key] = len(group_ids)
            entries.append((idx, item, max(0, int(length_fn(item))), group_ids[key]))
        entries.sort(key=lambda e: (e[3], e[2], e[0]))
        return entries

    def execute(
        self,
        items: Sequence[Any],
        *,
        length_fn: Optional[Callable[[Any], int]] = None,
        compat_key_fn: Optional[Callable[[Any], Any]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> List[BatchItemResult]:
        """Execute a sequence of synthesis items in length-bucketed micro-batches.

        Returns ``List[BatchItemResult]`` in the exact original input order
        (``results[i].index == i``).
        """
        if not items:
            return []

        if self.device_faulted:
            err = self.fatal_error or SuccessTTSDeviceFaultError("Executor is in device_faulted state.")
            if self.raise_on_device_fault:
                raise err
            return [
                BatchItemResult(index=i, ok=False, result=None, error=err, batch_size_used=0)
                for i in range(len(items))
            ]

        eff_length_fn = length_fn or self.length_fn
        eff_compat_fn = compat_key_fn if compat_key_fn is not None else self.compat_key_fn

        results: List[Optional[BatchItemResult]] = [None] * len(items)
        pending = self._sort_pending(items, eff_length_fn, eff_compat_fn)

        while pending:
            if self.device_faulted:
                err = self.fatal_error or SuccessTTSDeviceFaultError("Executor is in device_faulted state.")
                for orig_idx, _, _, _ in pending:
                    results[orig_idx] = BatchItemResult(
                        index=orig_idx,
                        ok=False,
                        result=None,
                        error=err,
                        batch_size_used=0,
                    )
                pending.clear()
                if self.raise_on_device_fault:
                    raise err
                break

            if should_stop is not None and should_stop():
                for orig_idx, _, _, _ in pending:
                    results[orig_idx] = BatchItemResult(
                        index=orig_idx,
                        ok=False,
                        result=None,
                        error=None,
                        batch_size_used=0,
                    )
                pending.clear()
                break

            batcher: LengthBucketBatcher[Tuple[int, Any, int, int]] = LengthBucketBatcher(
                max_batch_size=self._effective_batch_size,
                max_len_ratio=self.max_len_ratio,
            )
            bucket = batcher.pop_compatible_batch(
                pending,
                length_fn=lambda e: e[2],
                compat_key_fn=(lambda e: e[3]) if eff_compat_fn is not None else None,
            )

            bsz = len(bucket)
            if bsz == 1:
                orig_idx, orig_item, text_len, _ = bucket[0]
                item_res = self._execute_single_entry(
                    orig_idx,
                    orig_item,
                    text_len,
                    fallback_replayed=False,
                    allow_dynamic_cap=True,
                )
                results[orig_idx] = item_res
                if self.device_faulted and self.raise_on_device_fault:
                    assert self.fatal_error is not None
                    raise self.fatal_error
                if item_res.ok:
                    self._on_batch_success()
                continue

            # B > 1 path
            bucket_triples = [(orig_idx, orig_item, text_len) for orig_idx, orig_item, text_len, _ in bucket]
            exec_items, was_lowered_flags = self._prepare_dynamic_caps(bucket_triples)

            oom_exc: Optional[Exception] = None
            fault_exc: Optional[Exception] = None
            other_exc: Optional[Exception] = None
            batch_outputs: Optional[List[Any]] = None

            try:
                raw_out = self._batch_fn(exec_items)
                batch_outputs = list(raw_out)
                if len(batch_outputs) != bsz:
                    raise RuntimeError(
                        f"batch_fn returned {len(batch_outputs)} results for batch of size {bsz}"
                    )
            except Exception as exc:
                if is_oom_error(exc):
                    oom_exc = exc
                elif is_device_fault_error(exc):
                    fault_exc = exc
                else:
                    other_exc = exc

            # Clear exec_items reference before potential memory release
            exec_items = []

            if oom_exc is not None:
                # Exited except block cleanly; drop traceback before GC + empty_cache.
                oom_exc.__traceback__ = None
                self._release_memory()
                self._on_oom_step_down()
                self.fallback_replay_count += bsz
                for orig_idx, orig_item, text_len, _ in bucket:
                    if self.device_faulted:
                        err = self.fatal_error or SuccessTTSDeviceFaultError("Device faulted during replay.")
                        results[orig_idx] = BatchItemResult(
                            index=orig_idx,
                            ok=False,
                            result=None,
                            error=err,
                            batch_size_used=0,
                            fallback_replayed=True,
                        )
                        continue
                    results[orig_idx] = self._execute_single_entry(
                        orig_idx,
                        orig_item,
                        text_len,
                        fallback_replayed=True,
                        allow_dynamic_cap=True,
                    )
                if self.device_faulted and self.raise_on_device_fault:
                    assert self.fatal_error is not None
                    raise self.fatal_error
                continue

            if fault_exc is not None:
                self._mark_device_fault(fault_exc)
                for orig_idx, _, _, _ in bucket:
                    results[orig_idx] = BatchItemResult(
                        index=orig_idx,
                        ok=False,
                        result=None,
                        error=fault_exc,
                        batch_size_used=bsz,
                    )
                if self.raise_on_device_fault:
                    raise fault_exc
                continue

            if other_exc is not None:
                # Isolate per-item input/runtime errors without OOM backoff or device_faulted.
                self.fallback_replay_count += bsz
                for orig_idx, orig_item, text_len, _ in bucket:
                    if self.device_faulted:
                        err = self.fatal_error or SuccessTTSDeviceFaultError("Device faulted during replay.")
                        results[orig_idx] = BatchItemResult(
                            index=orig_idx,
                            ok=False,
                            result=None,
                            error=err,
                            batch_size_used=0,
                            fallback_replayed=True,
                        )
                        continue
                    results[orig_idx] = self._execute_single_entry(
                        orig_idx,
                        orig_item,
                        text_len,
                        fallback_replayed=True,
                        allow_dynamic_cap=True,
                    )
                if self.device_faulted and self.raise_on_device_fault:
                    assert self.fatal_error is not None
                    raise self.fatal_error
                continue

            # Batch succeeded: check each item for dynamic max_mel_tokens hit
            assert batch_outputs is not None
            for (orig_idx, orig_item, _, _), out_item, was_lowered in zip(
                bucket, batch_outputs, was_lowered_flags
            ):
                if was_lowered and _result_hit_max_mel_tokens(out_item):
                    if self.device_faulted:
                        err = self.fatal_error or SuccessTTSDeviceFaultError("Device faulted during retry.")
                        results[orig_idx] = BatchItemResult(
                            index=orig_idx,
                            ok=False,
                            result=None,
                            error=err,
                            batch_size_used=0,
                            hit_max_steps_retried=True,
                        )
                        continue
                    results[orig_idx] = self._retry_full_cap_single(
                        orig_index=orig_idx,
                        orig_item=orig_item,
                        fallback_replayed=False,
                    )
                else:
                    results[orig_idx] = BatchItemResult(
                        index=orig_idx,
                        ok=True,
                        result=out_item,
                        error=None,
                        batch_size_used=bsz,
                        fallback_replayed=False,
                        hit_max_steps_retried=False,
                    )

            if self.device_faulted and self.raise_on_device_fault:
                assert self.fatal_error is not None
                raise self.fatal_error

            if not self.device_faulted:
                self._on_batch_success()

        final: List[BatchItemResult] = []
        for idx, res in enumerate(results):
            assert res is not None, f"Missing BatchItemResult for index {idx}"
            final.append(res)
        return final
