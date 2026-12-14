#!/usr/bin/env python3
"""Micro-batching benchmark for successTTS (B=1 vs B=2 vs B=4 on eval_set_48.jsonl).

Measures throughput (lines/hour), RTF, peak VRAM, and same-seed B=1 vs B>1
duration & WAV parity. Supports ``--dry-run`` for zero-GPU offline verification.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from successtts import (
    DEFAULT_SAMPLING_RATE,
    LengthBucketBatcher,
    SuccessTTSEngine,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
    get_profile,
)

DEFAULT_EVAL_SET = os.environ.get("SUCCESSTTS_EVAL_SET", "eval/eval_set_48.jsonl")
DEFAULT_INDEXTTS_REPO = os.environ.get("SUCCESSTTS_INDEXTTS_REPO", "../indextts/index-tts")
DEFAULT_MODEL_DIR = os.environ.get(
    "SUCCESSTTS_MODEL_DIR",
    os.environ.get("INDEXTTS_MODEL_DIR", os.path.join(DEFAULT_INDEXTTS_REPO, "checkpoints")),
)


def load_eval_samples(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "sample_id" not in row:
                row["sample_id"] = f"sample_{idx:03d}"
            samples.append(row)
            if limit is not None and len(samples) >= limit:
                break
    return samples


def decode_wav_float32(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    pcm16 = np.frombuffer(frames, dtype=np.int16)
    return pcm16.astype(np.float32) / 32767.0, sr


def compare_against_baseline(
    baseline: Dict[str, SynthesisResult],
    candidate: Dict[str, SynthesisResult],
) -> Dict[str, Any]:
    dur_diffs: List[float] = []
    dur_rel_diffs: List[float] = []
    wav_rmses: List[float] = []
    wav_max_abs: List[float] = []
    per_sample_diffs: List[Tuple[float, str, float, float]] = []

    for sid, base_res in baseline.items():
        cand_res = candidate.get(sid)
        if cand_res is None:
            continue
        d_diff = abs(cand_res.duration - base_res.duration)
        dur_diffs.append(d_diff)
        dur_rel_diffs.append(d_diff / max(base_res.duration, 1e-6) * 100.0)
        per_sample_diffs.append((d_diff, sid, float(base_res.duration), float(cand_res.duration)))

        w_base, _ = decode_wav_float32(base_res.wav_bytes)
        w_cand, _ = decode_wav_float32(cand_res.wav_bytes)
        n = min(w_base.shape[0], w_cand.shape[0])
        if n > 0:
            diff = w_cand[:n] - w_base[:n]
            wav_rmses.append(float(np.sqrt(np.mean(diff * diff))))
            wav_max_abs.append(float(np.max(np.abs(diff))))

    per_sample_diffs.sort(key=lambda x: x[0], reverse=True)
    top5 = [
        {
            "sample_id": sid,
            "base_duration_s": round(b_dur, 4),
            "cand_duration_s": round(c_dur, 4),
            "abs_diff_s": round(diff_s, 4),
        }
        for diff_s, sid, b_dur, c_dur in per_sample_diffs[:5]
    ]

    return {
        "compared_samples": float(len(dur_diffs)),
        "duration_mae_s": float(np.mean(dur_diffs)) if dur_diffs else 0.0,
        "duration_max_diff_s": float(np.max(dur_diffs)) if dur_diffs else 0.0,
        "duration_mean_rel_diff_pct": float(np.mean(dur_rel_diffs)) if dur_rel_diffs else 0.0,
        "wav_mean_rmse": float(np.mean(wav_rmses)) if wav_rmses else 0.0,
        "wav_max_abs_diff": float(np.max(wav_max_abs)) if wav_max_abs else 0.0,
        "top5_duration_diff_samples": top5,
    }


class DryRunMockEngine:
    """Deterministic zero-GPU mock engine for --dry-run benchmark validation."""

    def __init__(self, base_step_ms: float = 1.5) -> None:
        self.base_step_ms = float(base_step_ms)

    def _synth_one(self, params: SynthesisParams) -> SynthesisResult:
        # Deterministic waveform keyed by text + seed so B=1 and B>1 match exactly
        text_len = max(1, len(params.text.strip()))
        num_samples = min(DEFAULT_SAMPLING_RATE * 6, max(2205, text_len * 441))
        t = np.arange(num_samples, dtype=np.float32) / float(DEFAULT_SAMPLING_RATE)
        freq = 200.0 + float((sum(ord(c) for c in params.text) + params.seed) % 300)
        wav = (0.45 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        pcm16, ev = apply_pre_pcm_peak_limit_v2([wav], sampling_rate=DEFAULT_SAMPLING_RATE)
        wav_bytes = encode_pcm16_wav_bytes(pcm16, sampling_rate=DEFAULT_SAMPLING_RATE)
        duration = pcm16.shape[0] / float(DEFAULT_SAMPLING_RATE)
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sampling_rate=DEFAULT_SAMPLING_RATE,
            duration=duration,
            seed=params.seed,
            save_evidence=ev,
            timings={"gpu_total_s": self.base_step_ms / 1000.0},
        )

    def synthesize_batch(
        self,
        prepared_batch: Sequence[SynthesisParams],
        max_batch_size: Optional[int] = None,
    ) -> List[SynthesisResult]:
        if not prepared_batch:
            return []
        # Simulate shared-weight bandwidth amortization: sublinear batch latency
        sim_s = (self.base_step_ms / 1000.0) * (1.0 + 0.18 * (len(prepared_batch) - 1))
        time.sleep(sim_s)
        return [self._synth_one(p) for p in prepared_batch]


def build_params_list(
    samples: Sequence[Dict[str, Any]],
    seed: int,
    do_sample: bool = True,
) -> List[Tuple[str, SynthesisParams]]:
    pairs: List[Tuple[str, SynthesisParams]] = []
    for row in samples:
        sid = str(row["sample_id"])
        params = SynthesisParams(
            text=str(row["text"]),
            spk_audio_prompt=str(row["spk_wav"]),
            emo_audio_prompt=str(row["emo_wav"]) if row.get("emo_wav") else None,
            emo_alpha=float(row["default_emo_alpha"]) if row.get("default_emo_alpha") is not None else None,
            seed=int(seed),
            do_sample=bool(do_sample),
        )
        pairs.append((sid, params))
    return pairs


def run_benchmark_for_batch_size(
    engine: Any,
    sample_pairs: Sequence[Tuple[str, SynthesisParams]],
    batch_size: int,
    max_len_ratio: float,
    dry_run: bool,
) -> Tuple[Dict[str, Any], Dict[str, SynthesisResult]]:
    batcher: LengthBucketBatcher[Tuple[str, SynthesisParams]] = LengthBucketBatcher(
        max_batch_size=batch_size,
        max_len_ratio=max_len_ratio,
    )
    batches = batcher.batch(
        sample_pairs,
        length_fn=lambda pair: max(1, len(pair[1].text.strip())),
    )

    peak_vram_gb = 0.0
    if not dry_run:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    results_by_id: Dict[str, SynthesisResult] = {}
    t0 = time.perf_counter()
    for batch in batches:
        params_batch = [pair[1] for pair in batch]
        batch_results = engine.synthesize_batch(params_batch, max_batch_size=batch_size)
        for (sid, _), res in zip(batch, batch_results):
            results_by_id[sid] = res

    if not dry_run:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)

    wall_s = max(1e-9, time.perf_counter() - t0)
    total_audio_s = sum(res.duration for res in results_by_id.values())
    n_samples = len(results_by_id)
    lines_per_hour = n_samples / wall_s * 3600.0
    rtf = wall_s / max(total_audio_s, 1e-9)

    summary = {
        "micro_batch_size": int(batch_size),
        "max_len_ratio": float(max_len_ratio),
        "num_samples": int(n_samples),
        "num_batches": int(len(batches)),
        "avg_batch_size": float(n_samples / max(1, len(batches))),
        "wall_s": round(wall_s, 4),
        "total_audio_s": round(total_audio_s, 4),
        "lines_per_hour": round(lines_per_hour, 2),
        "rtf": round(rtf, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "dry_run": bool(dry_run),
    }
    return summary, results_by_id


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark successTTS single-process micro-batching (B=1 vs B=2 vs B=4)."
    )
    parser.add_argument(
        "--eval-set",
        default=DEFAULT_EVAL_SET,
        help=f"Path to eval JSONL (default: {DEFAULT_EVAL_SET}).",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Micro-batch sizes to benchmark (default: 1 2 4).",
    )
    parser.add_argument(
        "--max-len-ratio",
        type=float,
        default=1.5,
        help="Maximum length ratio within a length bucket (default: 1.5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of eval samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed seed for B=1 vs B>1 parity comparison (default: 42).",
    )
    parser.add_argument(
        "--profile",
        default="pc_16g",
        help="Hardware profile name (default: pc_16g).",
    )
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="IndexTTS2 checkpoints directory (ignored in --dry-run).",
    )
    parser.add_argument(
        "--indextts-repo",
        default=DEFAULT_INDEXTTS_REPO,
        help="Upstream index-tts repository directory (ignored in --dry-run).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device override (e.g., cuda:0).",
    )
    parser.add_argument(
        "--frontend-v2",
        action="store_true",
        help="Enable v2 pronunciation/glossary frontend.",
    )
    parser.add_argument(
        "--glossary-path",
        default=None,
        help="Glossary YAML path or built-in preset (e.g. hybrid, a, b).",
    )
    parser.add_argument(
        "--save-wavs-dir",
        default=None,
        help="Optional directory to save synthesized WAVs (first repeat) per batch size.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of consecutive rounds over the eval set for soak/stability testing (default: 1).",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    parser.add_argument(
        "--greedy-parity",
        action="store_true",
        help=(
            "Use greedy GPT decoding (do_sample=False) with fixed per-sample CFM noise "
            "to verify mathematical B=1 vs B>1 parity and print Top-5 duration diff sample IDs."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline validation using deterministic CPU mock engine (no GPU/weights loaded).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    eval_path = Path(args.eval_set)
    if not eval_path.is_file():
        raise SystemExit(f"Eval set not found: {eval_path}")

    samples = load_eval_samples(eval_path, limit=args.limit)
    if not samples:
        raise SystemExit(f"Eval set is empty: {eval_path}")

    sample_pairs = build_params_list(samples, seed=args.seed, do_sample=not args.greedy_parity)

    if args.dry_run:
        engine: Any = DryRunMockEngine()
    else:
        profile = get_profile(args.profile)
        engine = SuccessTTSEngine(
            profile=profile,
            model_dir=args.model_dir,
            indextts_repo_dir=args.indextts_repo,
            device=args.device,
            lazy_load=False,
            frontend_v2=args.frontend_v2,
            glossary_path=args.glossary_path,
        )
        # Warmup 1 sample so model compilation / caches stabilize before timed runs
        engine.synthesize_batch([sample_pairs[0][1]])

    summaries: List[Dict[str, Any]] = []
    baseline_results: Optional[Dict[str, SynthesisResult]] = None
    repeat_rounds = max(1, int(args.repeat))

    for bsz in args.batch_sizes:
        if bsz < 1:
            raise SystemExit(f"Invalid batch size: {bsz}")
        round_summaries: List[Dict[str, Any]] = []
        first_res_map: Optional[Dict[str, SynthesisResult]] = None
        for r_idx in range(repeat_rounds):
            s_round, res_map = run_benchmark_for_batch_size(
                engine=engine,
                sample_pairs=sample_pairs,
                batch_size=bsz,
                max_len_ratio=args.max_len_ratio,
                dry_run=args.dry_run,
            )
            round_summaries.append(s_round)
            if r_idx == 0:
                first_res_map = res_map
                if args.save_wavs_dir:
                    save_root = Path(args.save_wavs_dir) / f"b{bsz}"
                    save_root.mkdir(parents=True, exist_ok=True)
                    for sid, sres in res_map.items():
                        (save_root / f"{sid}.wav").write_bytes(sres.wav_bytes)
            if repeat_rounds > 1:
                print(
                    f"[soak B={bsz} round {r_idx + 1}/{repeat_rounds}] "
                    f"lines/h={s_round['lines_per_hour']:.1f} rtf={s_round['rtf']:.4f} "
                    f"vram_peak_gb={s_round['peak_vram_gb']:.3f}",
                    flush=True,
                )

        assert first_res_map is not None
        total_wall = sum(rs["wall_s"] for rs in round_summaries)
        total_audio = sum(rs["total_audio_s"] for rs in round_summaries)
        total_lines = len(sample_pairs) * repeat_rounds
        summary = dict(round_summaries[0])
        summary["repeat_rounds"] = repeat_rounds
        summary["total_lines"] = total_lines
        summary["wall_s"] = round(total_wall, 4)
        summary["total_audio_s"] = round(total_audio, 4)
        summary["lines_per_hour"] = round(total_lines * 3600.0 / total_wall, 2) if total_wall > 0 else 0.0
        summary["rtf"] = round(total_wall / total_audio, 4) if total_audio > 0 else 0.0
        summary["peak_vram_gb"] = round(max(rs["peak_vram_gb"] for rs in round_summaries), 3)
        summary["per_round_vram_gb"] = [rs["peak_vram_gb"] for rs in round_summaries]
        summary["per_round_lines_per_hour"] = [rs["lines_per_hour"] for rs in round_summaries]
        res_map = first_res_map
        if bsz == 1 and baseline_results is None:
            baseline_results = res_map
            summary["parity_vs_b1"] = {
                "compared_samples": float(len(res_map)),
                "duration_mae_s": 0.0,
                "duration_max_diff_s": 0.0,
                "duration_mean_rel_diff_pct": 0.0,
                "wav_mean_rmse": 0.0,
                "wav_max_abs_diff": 0.0,
            }
        elif baseline_results is not None:
            summary["parity_vs_b1"] = compare_against_baseline(baseline_results, res_map)
        summaries.append(summary)

    report = {
        "eval_set": str(eval_path),
        "num_samples": len(sample_pairs),
        "seed": int(args.seed),
        "greedy_parity": bool(args.greedy_parity),
        "dry_run": bool(args.dry_run),
        "profile": args.profile,
        "results": summaries,
    }

    print("| B | Batches | Avg B | Wall (s) | Audio (s) | Lines/h | RTF | Peak VRAM (GB) | Dur MAE (s) | WAV RMSE |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        parity = s.get("parity_vs_b1", {})
        print(
            f"| {s['micro_batch_size']} | {s['num_batches']} | {s['avg_batch_size']:.2f} "
            f"| {s['wall_s']:.3f} | {s['total_audio_s']:.2f} | {s['lines_per_hour']:.1f} "
            f"| {s['rtf']:.4f} | {s['peak_vram_gb']:.3f} "
            f"| {parity.get('duration_mae_s', 0.0):.4f} | {parity.get('wav_mean_rmse', 0.0):.6f} |"
        )

    for s in summaries:
        parity = s.get("parity_vs_b1", {})
        top5 = parity.get("top5_duration_diff_samples") or []
        if top5:
            print(f"\nTop-5 max duration diff samples vs B=1 (B={s['micro_batch_size']}):")
            for item in top5:
                print(
                    f"  - {item['sample_id']}: base={item['base_duration_s']:.4f}s "
                    f"cand={item['cand_duration_s']:.4f}s diff={item['abs_diff_s']:.4f}s"
                )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
