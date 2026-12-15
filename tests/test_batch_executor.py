"""CPU-only unit tests for SyncBatchExecutor and pre_pcm_peak_limit_v2 contract."""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from successtts.batch_executor import (
    BatchItemResult,
    SuccessTTSDeviceFaultError,
    SyncBatchExecutor,
    is_device_fault_error,
    is_input_error,
    is_oom_error,
)
from successtts.engine import (
    DEFAULT_SAMPLING_RATE,
    SAVE_POLICY_ID,
    SAVE_POLICY_MAX_FLOAT_PEAK,
    SAVE_POLICY_TARGET_PEAK,
    SuccessTTSOOMError,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
)


@dataclass
class _DummyItem:
    item_id: str
    text: str
    max_mel_tokens: int = 1500
    group: str = "default"


def _make_synth_result(tag: str, hit_max: bool = False, cap_used: int = 1500) -> SynthesisResult:
    return SynthesisResult(
        wav_bytes=f"wav:{tag}".encode("utf-8"),
        sampling_rate=DEFAULT_SAMPLING_RATE,
        duration=1.0,
        seed=0,
        save_evidence={
            "policy_id": SAVE_POLICY_ID,
            "hit_max_mel_tokens": bool(hit_max),
            "cap_used": int(cap_used),
            "tag": tag,
        },
    )


class TestSyncBatchExecutorOrderingAndBucketing(unittest.TestCase):
    def test_order_and_identity_preserved_across_length_buckets(self) -> None:
        observed_batches: List[List[str]] = []

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            observed_batches.append([x.item_id for x in batch])
            return [_make_synth_result(x.item_id, cap_used=x.max_mel_tokens) for x in batch]

        def single_fn(item: _DummyItem) -> SynthesisResult:
            observed_batches.append([item.item_id])
            return _make_synth_result(item.item_id, cap_used=item.max_mel_tokens)

        items = [
            _DummyItem("long_0", "x" * 60),
            _DummyItem("short_1", "a" * 10),
            _DummyItem("med_2", "b" * 24),
            _DummyItem("short_3", "c" * 12),
            _DummyItem("long_4", "y" * 70),
            _DummyItem("short_5", "d" * 11),
            _DummyItem("med_6", "e" * 28),
            _DummyItem("short_7", "f" * 14),
        ]

        executor = SyncBatchExecutor(
            batch_fn=batch_fn,
            single_fn=single_fn,
            max_batch_size=3,
            max_len_ratio=1.5,
        )
        results = executor.execute(items)

        self.assertEqual(len(results), len(items))
        for idx, (item, res) in enumerate(zip(items, results)):
            self.assertIsInstance(res, BatchItemResult)
            self.assertEqual(res.index, idx)
            self.assertTrue(res.ok)
            self.assertIsNone(res.error)
            self.assertFalse(res.fallback_replayed)
            self.assertFalse(res.hit_max_steps_retried)
            self.assertEqual(res.result.save_evidence["tag"], item.item_id)

        # Verify every bucket respected max_batch_size and max_len_ratio
        by_id = {it.item_id: len(it.text) for it in items}
        for b in observed_batches:
            self.assertLessEqual(len(b), 3)
            lens = [by_id[i] for i in b]
            self.assertLessEqual(max(lens), min(lens) * 1.5 + 1e-9)

    def test_compat_key_fn_separates_incompatible_items(self) -> None:
        observed_groups: List[set] = []

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            observed_groups.append({x.group for x in batch})
            return [_make_synth_result(x.item_id) for x in batch]

        def single_fn(item: _DummyItem) -> SynthesisResult:
            observed_groups.append({item.group})
            return _make_synth_result(item.item_id)

        items = [
            _DummyItem("g1_0", "a" * 10, group="alpha"),
            _DummyItem("g2_1", "b" * 10, group="beta"),
            _DummyItem("g1_2", "c" * 11, group="alpha"),
            _DummyItem("g2_3", "d" * 11, group="beta"),
        ]
        executor = SyncBatchExecutor(
            batch_fn=batch_fn,
            single_fn=single_fn,
            max_batch_size=4,
            max_len_ratio=1.5,
        )
        results = executor.execute(items, compat_key_fn=lambda x: x.group)

        self.assertEqual([r.result.save_evidence["tag"] for r in results], ["g1_0", "g2_1", "g1_2", "g2_3"])
        self.assertTrue(all(len(g) == 1 for g in observed_groups))
        self.assertEqual(len(observed_groups), 2)

    def test_preloaded_tuple_default_length_fn_uses_processed_text(self) -> None:
        observed_sizes: List[int] = []

        def batch_fn(batch: Sequence[Any]) -> List[SynthesisResult]:
            observed_sizes.append(len(batch))
            return [_make_synth_result(p.text) for p, _ in batch]

        items = [
            (SynthesisParams(text="raw_long_" * 10, spk_audio_prompt="spk.wav"), {"processed_text": "1234567890"}),
            (SynthesisParams(text="x", spk_audio_prompt="spk.wav"), {"processed_text": "12345678901"}),
        ]
        executor = SyncBatchExecutor(batch_fn=batch_fn, max_batch_size=4, max_len_ratio=1.5)
        results = executor.execute(items)
        self.assertEqual(observed_sizes, [2])
        self.assertTrue(all(r.ok for r in results))


class TestSyncBatchExecutorOOMBackoff(unittest.TestCase):
    def test_oom_step_down_4_to_2_to_1_hold_window_and_probe_up(self) -> None:
        batch_sizes_seen: List[int] = []
        release_exc_infos: List[Any] = []
        oom_triggers = {4: 1, 2: 1}  # OOM once at B=4, once at B=2

        def release_hook() -> None:
            # Verify release_memory runs AFTER exiting the except block (no active exc_info).
            release_exc_infos.append(sys.exc_info())

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            bsz = len(batch)
            batch_sizes_seen.append(bsz)
            if oom_triggers.get(bsz, 0) > 0:
                oom_triggers[bsz] -= 1
                raise SuccessTTSOOMError(f"Synthetic OOM at B={bsz}")
            return [_make_synth_result(x.item_id) for x in batch]

        def single_fn(item: _DummyItem) -> SynthesisResult:
            batch_sizes_seen.append(1)
            return _make_synth_result(item.item_id)

        executor = SyncBatchExecutor(
            batch_fn=batch_fn,
            single_fn=single_fn,
            max_batch_size=4,
            max_len_ratio=1.5,
            oom_backoff_hold_batches=2,
            release_memory_fn=release_hook,
        )

        # Call 1: 4 items at B=4 -> OOM -> step down 4->2, replay 4 items at B=1
        res1 = executor.execute([_DummyItem(f"a{i}", "x" * 10) for i in range(4)])
        self.assertEqual(executor.effective_batch_size, 2)
        self.assertEqual(executor.oom_hold_remaining, 2)
        self.assertTrue(all(r.ok and r.fallback_replayed and r.batch_size_used == 1 for r in res1))
        self.assertEqual(release_exc_infos[-1], (None, None, None))

        # Call 2: 2 items at B=2 -> OOM -> step down 2->1, replay 2 items at B=1
        res2 = executor.execute([_DummyItem(f"b{i}", "x" * 10) for i in range(2)])
        self.assertEqual(executor.effective_batch_size, 1)
        self.assertEqual(executor.oom_hold_remaining, 2)
        self.assertTrue(all(r.ok and r.fallback_replayed and r.batch_size_used == 1 for r in res2))

        # Call 3: 2 single batches succeed -> hold window (2) expires -> probes 1 -> 2
        res3 = executor.execute([_DummyItem(f"c{i}", "x" * 10) for i in range(2)])
        self.assertTrue(all(r.ok and not r.fallback_replayed and r.batch_size_used == 1 for r in res3))
        self.assertEqual(executor.effective_batch_size, 2)
        self.assertEqual(executor.oom_hold_remaining, 2)

        # Call 4: 4 items executed as two B=2 batches -> hold window (2) expires -> probes 2 -> 4
        res4 = executor.execute([_DummyItem(f"d{i}", "x" * 10) for i in range(4)])
        self.assertTrue(all(r.ok and r.batch_size_used == 2 for r in res4))
        self.assertEqual(executor.effective_batch_size, 4)

        # Call 5: back to B=4
        res5 = executor.execute([_DummyItem(f"e{i}", "x" * 10) for i in range(4)])
        self.assertTrue(all(r.ok and r.batch_size_used == 4 for r in res5))
        self.assertFalse(executor.device_faulted)

    def test_oom_at_b1_stops_retrying_and_records_error(self) -> None:
        single_calls = 0

        def single_fn(item: _DummyItem) -> SynthesisResult:
            nonlocal single_calls
            single_calls += 1
            raise RuntimeError("HIP out of memory: tried to allocate 2.00 GiB")

        executor = SyncBatchExecutor(
            single_fn=single_fn,
            max_batch_size=1,
            oom_backoff_hold_batches=4,
        )
        results = executor.execute([_DummyItem("oom_item", "x" * 20)])

        self.assertEqual(single_calls, 1)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].ok)
        self.assertIsNotNone(results[0].error)
        self.assertTrue(is_oom_error(results[0].error))
        self.assertFalse(results[0].fallback_replayed)
        self.assertEqual(results[0].batch_size_used, 1)
        self.assertFalse(executor.device_faulted)


class TestSyncBatchExecutorDeviceFaultAndInputErrors(unittest.TestCase):
    def test_device_fault_marks_faulted_without_retrying(self) -> None:
        batch_calls = 0
        single_calls = 0

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            nonlocal batch_calls
            batch_calls += 1
            raise RuntimeError("HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: GPU fault")

        def single_fn(item: _DummyItem) -> SynthesisResult:
            nonlocal single_calls
            single_calls += 1
            return _make_synth_result(item.item_id)

        items = [_DummyItem(f"it_{i}", "x" * 10) for i in range(6)]
        executor = SyncBatchExecutor(
            batch_fn=batch_fn,
            single_fn=single_fn,
            max_batch_size=3,
        )
        results = executor.execute(items)

        self.assertTrue(executor.device_faulted)
        self.assertIsNotNone(executor.fatal_error)
        self.assertTrue(is_device_fault_error(executor.fatal_error))
        self.assertEqual(batch_calls, 1)
        self.assertEqual(single_calls, 0)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(not r.ok and r.error is executor.fatal_error for r in results))

        # Subsequent execute() calls must not invoke backend when already device_faulted
        res_after = executor.execute([_DummyItem("later", "x" * 10)])
        self.assertEqual(batch_calls, 1)
        self.assertEqual(single_calls, 0)
        self.assertFalse(res_after[0].ok)

    def test_device_fault_raises_when_configured(self) -> None:
        def single_fn(item: _DummyItem) -> SynthesisResult:
            raise RuntimeError("CUDA error: device-side assert triggered")

        executor = SyncBatchExecutor(
            single_fn=single_fn,
            max_batch_size=1,
            raise_on_device_fault=True,
        )
        with self.assertRaises(RuntimeError):
            executor.execute([_DummyItem("bad", "x" * 10)])
        self.assertTrue(executor.device_faulted)

    def test_input_error_isolates_single_item_without_backoff_or_fault(self) -> None:
        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            for item in batch:
                if item.item_id == "bad_ref":
                    raise FileNotFoundError(f"missing ref for {item.item_id}")
            return [_make_synth_result(x.item_id) for x in batch]

        def single_fn(item: _DummyItem) -> SynthesisResult:
            if item.item_id == "bad_ref":
                raise FileNotFoundError(f"missing ref for {item.item_id}")
            if item.item_id == "bad_val":
                raise ValueError("invalid emo_alpha")
            return _make_synth_result(item.item_id)

        items = [
            _DummyItem("ok_0", "x" * 10),
            _DummyItem("bad_ref", "x" * 10),
            _DummyItem("ok_2", "x" * 10),
        ]
        executor = SyncBatchExecutor(
            batch_fn=batch_fn,
            single_fn=single_fn,
            max_batch_size=4,
        )
        results = executor.execute(items)

        self.assertFalse(executor.device_faulted)
        self.assertEqual(executor.effective_batch_size, 4)
        self.assertEqual(executor.oom_count, 0)
        self.assertTrue(results[0].ok and results[0].fallback_replayed)
        self.assertFalse(results[1].ok)
        self.assertIsInstance(results[1].error, FileNotFoundError)
        self.assertTrue(is_input_error(results[1].error))
        self.assertTrue(results[2].ok and results[2].fallback_replayed)

        # Single-item ValueError also stays isolated
        res_val = executor.execute([_DummyItem("bad_val", "x" * 10)])
        self.assertFalse(res_val[0].ok)
        self.assertIsInstance(res_val[0].error, ValueError)
        self.assertFalse(executor.device_faulted)
        self.assertEqual(executor.effective_batch_size, 4)


class TestSyncBatchExecutorDynamicMaxMelTokens(unittest.TestCase):
    def test_dynamic_cap_disabled_by_default_preserves_original_cap(self) -> None:
        caps_seen: List[int] = []

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            caps_seen.extend(x.max_mel_tokens for x in batch)
            return [_make_synth_result(x.item_id, cap_used=x.max_mel_tokens) for x in batch]

        executor = SyncBatchExecutor(batch_fn=batch_fn, max_batch_size=4)
        self.assertFalse(executor.enable_dynamic_max_mel_tokens)
        items = [_DummyItem("s0", "hello", max_mel_tokens=1500), _DummyItem("s1", "world", max_mel_tokens=1500)]
        results = executor.execute(items)

        self.assertEqual(caps_seen, [1500, 1500])
        self.assertTrue(all(r.ok and not r.hit_max_steps_retried for r in results))

    def test_dynamic_cap_hit_retries_only_affected_item_at_b1_full_cap(self) -> None:
        batch_caps: List[Tuple[str, int]] = []
        single_caps: List[Tuple[str, int]] = []

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            out = []
            for x in batch:
                batch_caps.append((x.item_id, x.max_mel_tokens))
                # Simulate "retry_ok" and "still_hit" hitting the lowered dynamic cap
                hit = x.item_id in ("retry_ok", "still_hit") and x.max_mel_tokens < 1500
                out.append(_make_synth_result(x.item_id, hit_max=hit, cap_used=x.max_mel_tokens))
            return out

        def single_fn(item: _DummyItem) -> SynthesisResult:
            single_caps.append((item.item_id, item.max_mel_tokens))
            # "retry_ok" succeeds cleanly at full cap; "still_hit" STILL hits max_mel_tokens at full cap!
            hit = item.item_id == "still_hit"
            return _make_synth_result(item.item_id, hit_max=hit, cap_used=item.max_mel_tokens)

        items = [
            _DummyItem("clean", "a" * 10, max_mel_tokens=1500),
            _DummyItem("retry_ok", "b" * 10, max_mel_tokens=1500),
            _DummyItem("still_hit", "c" * 10, max_mel_tokens=1500),
        ]
        executor = SyncBatchExecutor(
            batch_fn=batch_fn,
            single_fn=single_fn,
            max_batch_size=4,
            enable_dynamic_max_mel_tokens=True,
            dynamic_mel_tokens_per_char=14.0,
            dynamic_mel_tokens_floor=240,
            dynamic_mel_tokens_headroom=120,
        )
        results = executor.execute(items)

        # Dynamic estimate for len=10: max(240, ceil(10*14)+120) = 260 < 1500
        self.assertEqual(batch_caps, [("clean", 260), ("retry_ok", 260), ("still_hit", 260)])
        # Only the two items that hit the lowered cap were retried at B=1 with full 1500 cap
        self.assertEqual(single_caps, [("retry_ok", 1500), ("still_hit", 1500)])

        # Item 0: clean batch pass, no retry
        self.assertTrue(results[0].ok)
        self.assertFalse(results[0].hit_max_steps_retried)
        self.assertEqual(results[0].batch_size_used, 3)
        self.assertFalse(results[0].result.save_evidence["hit_max_mel_tokens"])

        # Item 1: retried at B=1 full cap, succeeded without hitting max
        self.assertTrue(results[1].ok)
        self.assertTrue(results[1].hit_max_steps_retried)
        self.assertEqual(results[1].batch_size_used, 1)
        self.assertEqual(results[1].result.save_evidence["cap_used"], 1500)
        self.assertFalse(results[1].result.save_evidence["hit_max_mel_tokens"])

        # Item 2: retried at B=1 full cap, STILL hit max -> preserved so platform rejects truncated audio
        self.assertTrue(results[2].ok)
        self.assertTrue(results[2].hit_max_steps_retried)
        self.assertEqual(results[2].batch_size_used, 1)
        self.assertEqual(results[2].result.save_evidence["cap_used"], 1500)
        self.assertTrue(results[2].result.save_evidence["hit_max_mel_tokens"])
        self.assertEqual(executor.hit_max_steps_retry_count, 2)


class TestPrePcmPeakLimitV2Contract(unittest.TestCase):
    def test_fixed_vector_peak_under_0_89_and_deterministic_evidence(self) -> None:
        # Segment 0: hot signal with peak 1.25 (including negative peak -1.25) -> must be attenuated
        seg_hot = np.array([0.0, 0.625, -1.25, 1.0, -0.5], dtype=np.float32)
        # Segment 1: quiet signal with peak 0.40 -> unity gain (1.0)
        seg_quiet = np.array([0.0, 0.20, -0.40, 0.10], dtype=np.float32)

        pcm16, evidence = apply_pre_pcm_peak_limit_v2(
            [seg_hot, seg_quiet],
            sampling_rate=DEFAULT_SAMPLING_RATE,
            interval_silence_ms=0,
        )

        # Deterministic gain and evidence checks
        self.assertEqual(evidence["policy_id"], SAVE_POLICY_ID)
        self.assertAlmostEqual(evidence["max_float_peak"], SAVE_POLICY_MAX_FLOAT_PEAK, places=6)
        self.assertAlmostEqual(evidence["target_float_peak"], SAVE_POLICY_TARGET_PEAK, places=6)
        self.assertEqual(len(evidence["segments"]), 2)

        expected_hot_gain = SAVE_POLICY_TARGET_PEAK / 1.25
        self.assertAlmostEqual(evidence["segments"][0]["preclamp_peak_float"], 1.25, places=6)
        self.assertAlmostEqual(evidence["segments"][0]["applied_gain"], expected_hot_gain, places=6)
        self.assertAlmostEqual(evidence["segments"][0]["post_gain_peak_float"], SAVE_POLICY_TARGET_PEAK, places=5)

        self.assertAlmostEqual(evidence["segments"][1]["preclamp_peak_float"], 0.40, places=6)
        self.assertAlmostEqual(evidence["segments"][1]["applied_gain"], 1.0, places=6)
        self.assertAlmostEqual(evidence["segments"][1]["post_gain_peak_float"], 0.40, places=6)

        # Platform save_synth_audio gate: peak <= 0.89 under both 32767 and 32768 denominators
        self.assertEqual(pcm16.dtype, np.int16)
        self.assertEqual(pcm16.shape[0], seg_hot.size + seg_quiet.size)
        self.assertLessEqual(evidence["saved_pcm_peak_float"], 0.89)
        platform_wav_facts_peak = float(np.max(np.abs(pcm16.astype(np.int32)))) / 32768.0
        self.assertLessEqual(platform_wav_facts_peak, 0.89)

        # Determinism check: repeated invocation produces bit-exact PCM16 and identical evidence
        pcm16_b, evidence_b = apply_pre_pcm_peak_limit_v2(
            [seg_hot, seg_quiet],
            sampling_rate=DEFAULT_SAMPLING_RATE,
            interval_silence_ms=0,
        )
        np.testing.assert_array_equal(pcm16, pcm16_b)
        self.assertEqual(evidence, evidence_b)

    def test_should_stop_aborts_between_sub_batches(self) -> None:
        calls = 0

        def batch_fn(batch: Sequence[_DummyItem]) -> List[SynthesisResult]:
            nonlocal calls
            calls += 1
            return [_make_synth_result(x.item_id) for x in batch]

        items = [_DummyItem(f"it_{i}", "x" * 10) for i in range(8)]
        executor = SyncBatchExecutor(batch_fn=batch_fn, max_batch_size=4)
        results = executor.execute(items, should_stop=lambda: calls >= 1)

        self.assertEqual(calls, 1)
        self.assertFalse(executor.device_faulted)
        executed = [r for r in results if r.ok]
        skipped = [r for r in results if not r.ok]
        self.assertEqual(len(executed), 4)
        self.assertEqual(len(skipped), 4)
        self.assertTrue(all(r.batch_size_used == 0 and r.error is None for r in skipped))


if __name__ == "__main__":
    unittest.main()
