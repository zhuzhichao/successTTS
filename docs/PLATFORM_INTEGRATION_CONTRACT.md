# successTTS Platform Integration Contract (`engine_mode="successtts"`)

Target integration point: `/var/mnt/games2/dubbing/code/platform/dub/synth/batch_worker.py` (`load_engine(job)` + `audio_program_hash(...)` + `run_synth(...)`).

---

## 1. Exclusive GPU Lease (Single-Holder Rule)

- Any worker running `engine_mode="successtts"` **must** hold an exclusive `dub gpu lease` on the target GPU for the entire lifetime of the model.
- **Single-holder rule**: Never load `SuccessTTSEngine` alongside `indextts.service`, an ASR worker, or a second synth worker on the same GPU. Before starting the worker, the scheduler must stop/yield conflicting GPU services and verify exclusive lease ownership.
- **Single-thread GPU ownership**: Inside `batch_worker.py`, all GPU calls run synchronously on the single main worker thread via `SyncBatchExecutor`. CPU reference prefetch and WAV/receipt tail writes stay on their dedicated background threads.

---

## 2. `audio_program_hash` Coverage

When `engine_mode == "successtts"`, `audio_program_hash(...)` in `batch_worker.py` must include all sound-affecting code and runtime inputs:

| Field | Source | Notes |
| --- | --- | --- |
| `engine_mode` | `"successtts"` | Distinct from `"indextts"` and `"indextts25"`. |
| `audio` | AST of `SuccessTTSEngine` adapter in `batch_worker.py` + `save_synth_audio` | Same AST hashing rule (`audio_code`) as `BATCH_AUDIO`. |
| `successtts_sha256` | Combined SHA-256 of `successtts` core modules (`engine.py`, `batching.py`, `batch_executor.py`, `profiles.py`, `frontend/*.py`) or pinned git tree hash | Guarantees any engine/frontend change invalidates the program hash. |
| `infer_v2` | `entry["source_sha256"]` (verified against `sha(Path(entry["source"]))`) | Upstream `indextts/infer_v2.py` SHA-256. |
| `glossary_sha256` | `V2FrontendAdapter.glossary_sha256` (deterministic SHA-256 of merged `common` + `game` terms + `whitelist`) when `frontend_v2` / glossary is enabled, else `None` | Captures the exact effective layered glossary & whitelist state (never hash only a single raw file path). |
| `micro_batch_size` | `int(parameters["micro_batch_size"])` (e.g., `1`, `2`, `4`) | Batch size affects FP16/BF16 reduction order and RNG layout. |
| `reproducibility_level` | `"strict_b1"` (when `micro_batch_size == 1`) or `"batch_best_effort"` (when `micro_batch_size > 1`) | Explicitly recorded in both `audio_program_hash` and per-line receipts. |
| `save_policy` | `"pre_pcm_peak_limit_v2"` | Verified against `save_evidence["policy_id"]` on every line. |
| `parameters` | Filtered `AUDIO_PARAMETERS` subset | Same parameter coverage as `indextts`. |

> **User-Facing Behavior Note (Engine Switch & Seed Reproducibility)**
>
> Switching a job from `engine_mode="indextts"` to `engine_mode="successtts"` **intentionally changes `audio_program_hash`**.
> Existing receipts' `seed` values **do not reproduce old `indextts` audio across the engine switch** (and at `micro_batch_size > 1`, `reproducibility_level="batch_best_effort"` means output also depends on batch composition). Re-synthesizing lines under `successtts` generates new audio and new receipts.

---

## 3. Audio Quality & Policy Gates

### 3.1 `pre_pcm_peak_limit_v2` Equivalence (`peak <= 0.89`)

- `SuccessTTSEngine` applies `apply_pre_pcm_peak_limit_v2(...)` targeting `0.8899` per segment before `* 32767.0` and `np.rint(...).astype(np.int16)`.
- This guarantees `saved_pcm_peak_float <= 0.89` (including negative-peak quantization boundary `-32767 / 32768`), matching `batch_worker.py`'s `save_synth_audio` check (`wav_facts(tmp)` rejects any file with `peak > 0.89`).
- The adapter verifies `save_evidence["policy_id"] == "pre_pcm_peak_limit_v2"` before replacing `tmp -> wav`.

### 3.2 `emo_alpha` Enforcement

- The platform adapter **must** enforce `row["emo_alpha"] in (1.0, 0.8)` before dispatching a line to `SyncBatchExecutor`, matching `batch_worker.py`:
  ```python
  if row["emo_alpha"] not in (1.0, 0.8):
      raise RuntimeError("情绪强度只放行 1.0 和 0.8")
  ```
- Invalid `emo_alpha` fails only that line (`<name>.fail.json`) without marking the GPU unhealthy or lowering `effective_batch_size`.

### 3.3 `hit_max_mel_tokens` -> `hit_max_steps` Mapping (Zero Silent Truncation)

1. `SuccessTTSEngine` records `save_evidence["hit_max_mel_tokens"]` (`bool`) for every synthesized utterance.
2. When `SyncBatchExecutor(..., enable_dynamic_max_mel_tokens=True)` lowers a bucket's `max_mel_tokens` below `row["max_steps"]` and an item returns `hit_max_mel_tokens=True`, `SyncBatchExecutor` **automatically retries only that item at `B=1` with its full original `row["max_steps"]`**, setting `BatchItemResult.hit_max_steps_retried = True`.
3. The platform adapter **must** require `"hit_max_mel_tokens"` to be explicitly present in `result.save_evidence` (rejecting/failing the line if the key is missing rather than silently defaulting via `.get("hit_max_mel_tokens", False)`), and map `bool(result.save_evidence["hit_max_mel_tokens"])` to `facts["hit_max_steps"]`.
4. If `facts["hit_max_steps"]` is still `True` after full-cap execution, `batch_worker.py` rejects the line (`RuntimeError("生成步数触顶，不留半截成品")`), deletes any partial WAV, and writes `<name>.fail.json`. Truncated audio is never accepted.

---

## 4. Per-Line Receipt Schema

### 4.1 Success Receipt: `out/<name>.json`

Preserves all existing `batch_worker.py` fields and adds `successtts` batch/audit metadata:

```json
{
  "tool": "batch_worker",
  "tool_version": "platform-batch-worker-1",
  "name": "<line_name>",
  "task_id": "<task_id>",
  "round": 1,
  "chunk": "<chunk_stem>",
  "line_id": "<line_id>",
  "device": "<device_id>",
  "text": "<utterance_text>",
  "text_sha256": "<sha256>",
  "seed": 42,
  "emo_alpha": 0.8,
  "max_steps": 1500,
  "timbre_ref_sha256": "<sha256>",
  "emotion_ref_sha256": "<sha256>",
  "wav": "<line_name>.wav",
  "sha256": "<wav_sha256>",
  "duration_s": 2.34,
  "peak": 0.8899,
  "elapsed_s": 0.412,
  "prepare_cpu_s": 0.015,
  "hit_max_steps": false,
  "save_evidence": {
    "policy_id": "pre_pcm_peak_limit_v2",
    "max_float_peak": 0.89,
    "target_float_peak": 0.8899,
    "saved_pcm_peak_float": 0.8899,
    "infer_v2_sha256": "<sha256>",
    "hit_max_mel_tokens": false
  },
  "batch_size_used": 4,
  "batch_index": 0,
  "batch_seed": 42,
  "batch_members": ["line_001", "line_002", "line_003", "line_004"],
  "fallback_replayed": false,
  "hit_max_steps_retried": false,
  "reproducibility_level": "batch_best_effort",
  "engine": {
    "name": "successtts",
    "engine_mode": "successtts",
    "infer_v2_sha256": "<sha256>",
    "successtts_sha256": "<sha256>",
    "glossary_sha256": "<V2FrontendAdapter.glossary_sha256_or_null>",
    "micro_batch_size": 4,
    "reproducibility_level": "batch_best_effort",
    "save_policy": "pre_pcm_peak_limit_v2",
    "worker": "platform-batch-worker-1"
  },
  "created_at": "2026-12-14T13:30:00+0800"
}
```

Batch audit fields required on every success receipt:
- `batch_size_used` (`int`): actual micro-batch size executed for this line (e.g. `4`, `2`, or `1` after fallback replay).
- `batch_index` (`int`): 0-based slot index of this line inside the executed micro-batch (`0` for `B=1`).
- `batch_seed` (`int`): effective RNG seed applied to this micro-batch/line.
- `batch_members` (`list[str]`): ordered list of line names/IDs that co-executed in the same micro-batch (single-element `[name]` for `B=1`), enabling exact forensic replay under `batch_best_effort`.

### 4.2 Failure Receipt: `out/<name>.fail.json`

Matches existing `batch_worker.py` schema so scheduler retry/reroute logic works unchanged:

```json
{
  "name": "<line_name>",
  "task_id": "<task_id>",
  "round": 1,
  "chunk": "<chunk_stem>",
  "device": "<device_id>",
  "error_type": "显存不足",
  "error": "<truncated_message_500>",
  "traceback_tail": "<truncated_traceback_1500>",
  "at": "2026-12-14T13:30:00+0800"
}
```

---

## 5. OOM Backoff & `handheld-gpu` Auto-Reroute to PC

1. **Micro-batch OOM backoff**: On `SuccessTTSOOMError` (or CUDA/ROCm OOM `RuntimeError`) at `B > 1`, `SyncBatchExecutor` exits the `except` block first (releasing tensor references), runs `gc.collect()` + `torch.cuda.empty_cache()`, steps down `effective_batch_size` (`4 -> 2 -> 1`), holds for `oom_backoff_hold_batches` (default `8`), and replays only the failed sub-batch at `B=1`.
2. **`B=1` OOM -> Platform Reroute**: If a line still raises `SuccessTTSOOMError` (or CUDA/ROCm OOM) at `B=1`, `SyncBatchExecutor` stops retrying and returns `BatchItemResult(ok=False, error=exc)`. The `batch_worker.py` adapter maps `is_oom_error(res.error)` to `error_type="显存不足"` in `out/<name>.fail.json`. On `handheld-gpu` (8 GB VRAM), the platform scheduler inspects `error_type == "显存不足"` and automatically reroutes that line to a PC GPU node.
3. **Fatal Device Faults**: On non-OOM accelerator faults (`HSA_STATUS_ERROR`, `device-side assert`, `CUDA error`, etc.), `SyncBatchExecutor` sets `executor.device_faulted = True` without retrying. `batch_worker.py` writes `.fail.json` for affected items, records the fault in `progress.json`, and exits cleanly so the scheduler can quarantine/reset the GPU node rather than looping on a wedged device.

---

## 6. End-to-End Platform Adapter Acceptance Checklist

Before enabling `engine_mode="successtts"` in production `batch_worker.py`, verify every item below:

- [ ] **Exclusive GPU Lease**: Worker acquires exclusive `dub gpu lease` before model load; no concurrent `indextts.service`, ASR worker, or second synth worker shares the GPU.
- [ ] **`audio_program_hash` Invalidation**: Hash includes `engine_mode="successtts"`, `successtts_sha256`, `infer_v2`, `V2FrontendAdapter.glossary_sha256` (merged common + game + whitelist), `micro_batch_size`, `reproducibility_level`, `save_policy="pre_pcm_peak_limit_v2"`, and filtered `AUDIO_PARAMETERS`.
- [ ] **Strict `hit_max_mel_tokens` Contract**: Adapter explicitly checks `"hit_max_mel_tokens" in result.save_evidence` (fails line if key is absent; never `.get(..., False)`) and rejects truncated audio (`hit_max_steps == True`) after full-cap retry.
- [ ] **Peak Limit & Policy Verification**: Adapter verifies `save_evidence["policy_id"] == "pre_pcm_peak_limit_v2"` and `wav_facts(tmp)["peak"] <= 0.89` before atomic `tmp -> wav` replace.
- [ ] **`emo_alpha` Guard**: Non-`{0.8, 1.0}` values fail only the offending line (`.fail.json`) without tripping GPU fault state or lowering `effective_batch_size`.
- [ ] **Complete Batch Audit Receipt**: Every `out/<name>.json` records `batch_size_used`, `batch_index`, `batch_seed`, `batch_members`, `fallback_replayed`, `hit_max_steps_retried`, `reproducibility_level`, and `engine.glossary_sha256`.
- [ ] **OOM vs Device Fault Separation**: `SuccessTTSOOMError` / CUDA-ROCm OOM triggers `B -> B/2 -> 1` backoff + `B=1` replay, and on `B=1` OOM writes `error_type="显存不足"` for `handheld-gpu -> PC` reroute without marking the GPU unhealthy; non-OOM fatal GPU faults immediately halt the worker and quarantine the node.
- [ ] **Parity Gate Sign-off**: Target GPU profile has passed `bench/verify_parity_gate.py` (CP1–CP4) at the configured `micro_batch_size` (e.g., `pc_16g` FP32 B=4 verified 48/48; `colab_l4_pytorch` remains B=1 until verified).
