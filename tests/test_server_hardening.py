"""CPU-only unit tests for P1-2 server & pipeline hardening and SyncBatchExecutor wiring."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from fastapi import HTTPException, UploadFile
from fastapi.responses import JSONResponse

import successtts.server as server_mod
from successtts.engine import SuccessTTSOOMError
from successtts.pipeline import AsyncDubbingPipeline, DubbingJob, PipelineOverloadedError


def _get_route_endpoint(app: Any, path: str) -> Any:
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"Route {path} not found")


class _BoundedChunkStream:
    """File-like stream that counts how many bytes were read to prove streaming abort."""

    def __init__(self, total_bytes: int) -> None:
        self.total_bytes = total_bytes
        self.bytes_read = 0
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if self.closed or self.bytes_read >= self.total_bytes:
            return b""
        remaining = self.total_bytes - self.bytes_read
        n = remaining if size is None or size < 0 else min(size, remaining)
        self.bytes_read += n
        return b"A" * n

    def close(self) -> None:
        self.closed = True


class TestPipelineHealthAndOverload(unittest.TestCase):
    def test_consecutive_gpu_failures_ignores_input_errors_and_resets_on_success(self) -> None:
        def controlled_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            if job.job_id.startswith("val_err"):
                raise ValueError("bad text input")
            if job.job_id.startswith("fnf_err"):
                raise FileNotFoundError("missing ref wav")
            if job.job_id.startswith("perm_err"):
                raise PermissionError("permission denied")
            if job.job_id.startswith("key_err"):
                raise KeyError("missing key")
            if job.job_id.startswith("gpu_err"):
                raise RuntimeError("GPU kernel runtime failure")
            return np.full(1102, 0.1, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                max_consecutive_gpu_failures=3,
                backend_fn=controlled_backend,
            )
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                health_ep = _get_route_endpoint(app, "/health")

                # 1. Input/validation errors must NOT increment consecutive_gpu_failures
                for jid, exc_cls in [
                    ("val_err_1", ValueError),
                    ("fnf_err_1", FileNotFoundError),
                    ("perm_err_1", PermissionError),
                    ("key_err_1", KeyError),
                    ("val_err_2", ValueError),
                ]:
                    with self.assertRaises(exc_cls):
                        pipe.submit(DubbingJob(job_id=jid, text="测试", spk_audio_prompt="r.wav")).result(timeout=5)
                self.assertEqual(pipe.consecutive_gpu_failures, 0)
                self.assertTrue(pipe.is_healthy)
                resp = health_ep()
                self.assertIsInstance(resp, dict)
                self.assertEqual(resp["status"], "healthy")

                # 2. First 2 GPU runtime errors -> still below threshold 3
                for idx in range(2):
                    with self.assertRaises(RuntimeError):
                        pipe.submit(
                            DubbingJob(job_id=f"gpu_err_{idx}", text="测试", spk_audio_prompt="r.wav")
                        ).result(timeout=5)
                self.assertEqual(pipe.consecutive_gpu_failures, 2)
                self.assertTrue(pipe.is_healthy)

                # 3. 3rd consecutive GPU error -> unhealthy, /health returns 503 with reason
                with self.assertRaises(RuntimeError):
                    pipe.submit(DubbingJob(job_id="gpu_err_2", text="测试", spk_audio_prompt="r.wav")).result(timeout=5)
                self.assertEqual(pipe.consecutive_gpu_failures, 3)
                self.assertFalse(pipe.is_healthy)
                self.assertIsNotNone(pipe.unhealthy_reason)

                resp_503 = health_ep()
                self.assertIsInstance(resp_503, JSONResponse)
                self.assertEqual(resp_503.status_code, 503)
                body = json.loads(resp_503.body.decode("utf-8"))
                self.assertEqual(body["status"], "unhealthy")
                self.assertEqual(body["consecutive_gpu_failures"], 3)
                self.assertIn("consecutive_gpu_failures=3", body["reason"])

                # 4. Subsequent success resets consecutive_gpu_failures to 0 and restores health
                out = pipe.submit(DubbingJob(job_id="ok_recover", text="恢复", spk_audio_prompt="r.wav")).result(
                    timeout=5
                )
                self.assertEqual(out.job_id, "ok_recover")
                self.assertEqual(pipe.consecutive_gpu_failures, 0)
                self.assertTrue(pipe.is_healthy)
                resp_ok = health_ep()
                self.assertIsInstance(resp_ok, dict)
                self.assertEqual(resp_ok["status"], "healthy")
            finally:
                pipe.shutdown(wait=True)

    def test_queue_depth_limit_raises_overloaded_and_maps_to_http_429(self) -> None:
        gate = threading.Event()
        entered = threading.Event()

        def blocking_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            entered.set()
            gate.wait(timeout=5)
            return np.full(1102, 0.1, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"fake_wav")
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                max_pending_jobs=2,
                prefetch_size=2,
                backend_fn=blocking_backend,
            )
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                v2_ep = _get_route_endpoint(app, "/v2/synthesize")
                v3_ep = _get_route_endpoint(app, "/v3/synthesize")
                v4_ep = _get_route_endpoint(app, "/v4/batch")

                # Fill both pending slots
                f1 = pipe.submit(DubbingJob(job_id="j1", text="一", spk_audio_prompt=str(ref_wav)))
                self.assertTrue(entered.wait(timeout=3))
                f2 = pipe.submit(DubbingJob(job_id="j2", text="二", spk_audio_prompt=str(ref_wav)))

                # 3rd submit directly raises PipelineOverloadedError
                with self.assertRaises(PipelineOverloadedError):
                    pipe.submit(DubbingJob(job_id="j3", text="三", spk_audio_prompt=str(ref_wav)))

                # /v2, /v3, /v4 all map PipelineOverloadedError -> HTTP 429
                with self.assertRaises(HTTPException) as ctx_v2:
                    v2_ep(server_mod.SynthesisV2Request(text="超载", audio_path=str(ref_wav)))
                self.assertEqual(ctx_v2.exception.status_code, 429)

                with self.assertRaises(HTTPException) as ctx_v3:
                    v3_ep(server_mod.SynthesisV3Request(text="超载", audio_path=str(ref_wav), n=1))
                self.assertEqual(ctx_v3.exception.status_code, 429)

                with self.assertRaises(HTTPException) as ctx_v4:
                    v4_ep(
                        server_mod.BatchSynthesisRequest(
                            items=[server_mod.BatchItemRequest(text="超载", audio_path=str(ref_wav))]
                        )
                    )
                self.assertEqual(ctx_v4.exception.status_code, 429)

                # Release blocked jobs and confirm clean completion
                gate.set()
                self.assertEqual(f1.result(timeout=5).job_id, "j1")
                self.assertEqual(f2.result(timeout=5).job_id, "j2")
            finally:
                gate.set()
                pipe.shutdown(wait=True)

    def test_sync_batch_executor_oom_backoff_wired_in_pipeline(self) -> None:
        batch_calls: List[int] = []
        single_calls: List[str] = []
        oom_triggered = False

        def single_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            single_calls.append(job.job_id)
            return np.full(1102, 0.1, dtype=np.float32)

        def batch_backend(items: Sequence[Tuple[DubbingJob, Dict[str, Any]]]) -> List[np.ndarray]:
            nonlocal oom_triggered
            batch_calls.append(len(items))
            if not oom_triggered and len(items) > 1:
                oom_triggered = True
                raise SuccessTTSOOMError("Simulated CUDA out of memory in micro-batch")
            return [np.full(1102, 0.1, dtype=np.float32) for _ in items]

        jobs = [
            DubbingJob(job_id=f"oom_{i}", text="相同长度台词", spk_audio_prompt="ref.wav", seed=i)
            for i in range(4)
        ]

        with AsyncDubbingPipeline(
            profile="pc_16g",
            micro_batch_size=4,
            prefetch_size=8,
            prefetch_fn=lambda job: {"text": job.text, "text_tokens": list(job.text)},
            backend_fn=single_backend,
            backend_batch_fn=batch_backend,
        ) as pipe:
            outputs = pipe.run_batch(jobs)
            self.assertEqual(len(outputs), 4)
            # If a B>1 batch ran and hit OOM, SyncBatchExecutor stepped down effective_batch_size
            if oom_triggered:
                self.assertLess(pipe.batch_executor.effective_batch_size, 4)
                self.assertGreaterEqual(pipe.batch_executor.oom_count, 1)
                self.assertGreaterEqual(len(single_calls), 2)

    def test_atomic_v4_batch_429_executes_zero_items_on_overload(self) -> None:
        gate = threading.Event()
        entered = threading.Event()
        executed_ids: List[str] = []

        def tracking_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            executed_ids.append(job.job_id)
            if job.job_id == "occupant":
                entered.set()
                gate.wait(timeout=5)
            return np.full(1102, 0.1, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"fake_wav")
            # Capacity = 3; 1 occupant leaves only 2 slots, so a 3-item /v4/batch must fail atomically!
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                max_pending_jobs=3,
                prefetch_size=4,
                backend_fn=tracking_backend,
            )
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                v4_ep = _get_route_endpoint(app, "/v4/batch")

                f_occ = pipe.submit(DubbingJob(job_id="occupant", text="占位", spk_audio_prompt=str(ref_wav)))
                self.assertTrue(entered.wait(timeout=3))

                with self.assertRaises(HTTPException) as ctx:
                    v4_ep(
                        server_mod.BatchSynthesisRequest(
                            items=[
                                server_mod.BatchItemRequest(job_id="b0", text="一", audio_path=str(ref_wav)),
                                server_mod.BatchItemRequest(job_id="b1", text="二", audio_path=str(ref_wav)),
                                server_mod.BatchItemRequest(job_id="b2", text="三", audio_path=str(ref_wav)),
                            ]
                        )
                    )
                self.assertEqual(ctx.exception.status_code, 429)

                # Release occupant and verify ZERO items from the rejected batch ever executed
                gate.set()
                f_occ.result(timeout=5)
                self.assertEqual(executed_ids, ["occupant"])
                self.assertEqual(pipe.pending_jobs, 0)
            finally:
                gate.set()
                pipe.shutdown(wait=True)

    def test_oom_does_not_increment_consecutive_gpu_failures_or_flip_health_503(self) -> None:
        def oom_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            if job.job_id.startswith("oom_"):
                raise SuccessTTSOOMError("Simulated 8GB handheld VRAM OOM")
            return np.full(1102, 0.1, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = AsyncDubbingPipeline(
                profile="handheld_8g",
                max_consecutive_gpu_failures=2,
                backend_fn=oom_backend,
            )
            try:
                app = server_mod.create_app(profile="handheld_8g", pipeline=pipe, data_root=tmpdir)
                health_ep = _get_route_endpoint(app, "/health")

                # Trigger 5 consecutive OOMs (well above max_consecutive_gpu_failures=2)
                for idx in range(5):
                    with self.assertRaises(SuccessTTSOOMError):
                        pipe.submit(
                            DubbingJob(job_id=f"oom_{idx}", text="长句测试", spk_audio_prompt="r.wav")
                        ).result(timeout=5)

                self.assertEqual(pipe.oom_events, 5)
                self.assertEqual(pipe.consecutive_gpu_failures, 0)
                self.assertTrue(pipe.is_healthy)
                self.assertIsNone(pipe.unhealthy_reason)

                resp = health_ep()
                self.assertIsInstance(resp, dict)
                self.assertEqual(resp["status"], "healthy")
                self.assertEqual(resp["oom_events"], 5)
                self.assertEqual(resp["consecutive_gpu_failures"], 0)
            finally:
                pipe.shutdown(wait=True)

    def test_gpu_stall_watchdog_flips_unhealthy_with_gpu_stalled(self) -> None:
        gate = threading.Event()
        entered = threading.Event()

        def stalled_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            entered.set()
            gate.wait(timeout=5)
            return np.full(1102, 0.1, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                max_gpu_stall_s=0.05,
                backend_fn=stalled_backend,
            )
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                health_ep = _get_route_endpoint(app, "/health")

                fut = pipe.submit(DubbingJob(job_id="stall_1", text="卡住测试", spk_audio_prompt="r.wav"))
                self.assertTrue(entered.wait(timeout=3))
                time.sleep(0.08)

                self.assertFalse(pipe.is_healthy)
                self.assertEqual(pipe.unhealthy_reason, "gpu_stalled")
                self.assertIsNotNone(pipe.gpu_inflight_s)
                self.assertGreater(pipe.gpu_inflight_s or 0.0, 0.05)

                resp_503 = health_ep()
                self.assertIsInstance(resp_503, JSONResponse)
                self.assertEqual(resp_503.status_code, 503)
                body = json.loads(resp_503.body.decode("utf-8"))
                self.assertEqual(body["status"], "unhealthy")
                self.assertEqual(body["reason"], "gpu_stalled")
                self.assertIsNotNone(body["gpu_inflight_s"])

                # Unblock and verify recovery + last_completed_at populated
                gate.set()
                fut.result(timeout=5)
                self.assertTrue(pipe.is_healthy)
                self.assertIsNone(pipe.unhealthy_reason)
                self.assertIsNotNone(pipe.last_completed_at)
                resp_ok = health_ep()
                self.assertIsInstance(resp_ok, dict)
                self.assertEqual(resp_ok["status"], "healthy")
                self.assertIsNotNone(resp_ok["last_completed_at"])
                self.assertIsNone(resp_ok["gpu_inflight_s"])
            finally:
                gate.set()
                pipe.shutdown(wait=True)


class TestServerInputLimitsAndStreamingUpload(unittest.TestCase):
    def test_v3_and_v4_input_limits_return_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"fake_wav")
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                backend_fn=lambda job, prep: np.full(1102, 0.1, dtype=np.float32),
            )
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                v2_ep = _get_route_endpoint(app, "/v2/synthesize")
                v3_ep = _get_route_endpoint(app, "/v3/synthesize")
                v4_ep = _get_route_endpoint(app, "/v4/batch")

                # /v3 n > 8 -> 400
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(server_mod.SynthesisV3Request(text="你好", audio_path=str(ref_wav), n=9))
                self.assertEqual(ctx.exception.status_code, 400)

                # /v3 n < 1 -> 400
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(server_mod.SynthesisV3Request(text="你好", audio_path=str(ref_wav), n=0))
                self.assertEqual(ctx.exception.status_code, 400)

                # /v3 text > 500 -> 400
                long_text = "测" * 501
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(server_mod.SynthesisV3Request(text=long_text, audio_path=str(ref_wav), n=1))
                self.assertEqual(ctx.exception.status_code, 400)

                # /v2 text > 500 -> 400
                with self.assertRaises(HTTPException) as ctx:
                    v2_ep(server_mod.SynthesisV2Request(text=long_text, audio_path=str(ref_wav)))
                self.assertEqual(ctx.exception.status_code, 400)

                # /v4 items > 64 -> 400
                too_many_items = [
                    server_mod.BatchItemRequest(text="短句", audio_path=str(ref_wav))
                    for _ in range(65)
                ]
                with self.assertRaises(HTTPException) as ctx:
                    v4_ep(server_mod.BatchSynthesisRequest(items=too_many_items))
                self.assertEqual(ctx.exception.status_code, 400)

                # /v4 per-item text > 500 -> 400
                with self.assertRaises(HTTPException) as ctx:
                    v4_ep(
                        server_mod.BatchSynthesisRequest(
                            items=[
                                server_mod.BatchItemRequest(text="正常", audio_path=str(ref_wav)),
                                server_mod.BatchItemRequest(text=long_text, audio_path=str(ref_wav)),
                            ]
                        )
                    )
                self.assertEqual(ctx.exception.status_code, 400)

                # Strict parameter bounds across /v2, /v3, /v4 -> HTTP 400
                for bad_kwargs in (
                    {"num_beams": 10},
                    {"num_beams": 0},
                    {"max_mel_tokens": 9999},
                    {"max_mel_tokens": 0},
                    {"cfg_rate": 5.0},
                    {"cfg_rate": -0.1},
                ):
                    with self.assertRaises(HTTPException) as ctx_v2:
                        v2_ep(server_mod.SynthesisV2Request(text="参数边界", audio_path=str(ref_wav), **bad_kwargs))
                    self.assertEqual(ctx_v2.exception.status_code, 400)

                    with self.assertRaises(HTTPException) as ctx_v3:
                        v3_ep(server_mod.SynthesisV3Request(text="参数边界", audio_path=str(ref_wav), **bad_kwargs))
                    self.assertEqual(ctx_v3.exception.status_code, 400)

                    with self.assertRaises(HTTPException) as ctx_v4:
                        v4_ep(
                            server_mod.BatchSynthesisRequest(
                                items=[
                                    server_mod.BatchItemRequest(
                                        text="参数边界", audio_path=str(ref_wav), **bad_kwargs
                                    )
                                ]
                            )
                        )
                    self.assertEqual(ctx_v4.exception.status_code, 400)
            finally:
                pipe.shutdown(wait=True)

    def test_streaming_upload_exceeding_max_upload_bytes_aborts_with_413(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                backend_fn=lambda job, prep: np.full(1102, 0.1, dtype=np.float32),
            )
            try:
                max_bytes = 256 * 1024  # 256 KiB
                app = server_mod.create_app(
                    profile="pc_16g",
                    pipeline=pipe,
                    data_root=tmpdir,
                    max_upload_bytes=max_bytes,
                )
                upload_ep = _get_route_endpoint(app, "/v1/upload_audio")

                # 0. Content-Length > max_upload_bytes -> immediate HTTP 413 with 0 bytes read
                cl_stream = _BoundedChunkStream(total_bytes=10 * 1024 * 1024)
                cl_upload = UploadFile(file=cl_stream, filename="cl_huge.wav")  # type: ignore[arg-type]
                with self.assertRaises(HTTPException) as ctx_cl:
                    upload_ep(
                        full_path="voice/cl_huge.wav",
                        audio=cl_upload,
                        content_length=str(max_bytes + 1),
                    )
                self.assertEqual(ctx_cl.exception.status_code, 413)
                self.assertEqual(cl_stream.bytes_read, 0)

                # 1. Oversized 10 MiB stream must abort early with 413 without reading all 10 MiB
                oversized_stream = _BoundedChunkStream(total_bytes=10 * 1024 * 1024)
                upload_file = UploadFile(file=oversized_stream, filename="huge.wav")  # type: ignore[arg-type]
                with self.assertRaises(HTTPException) as ctx:
                    upload_ep(full_path="voice/huge.wav", audio=upload_file)
                self.assertEqual(ctx.exception.status_code, 413)
                # Proves streaming abort happened right after crossing max_bytes (not buffering 10 MiB)
                self.assertLessEqual(oversized_stream.bytes_read, max_bytes + 64 * 1024)
                # Temporary .part file must be cleaned up
                ref_cache = Path(tmpdir) / "ref_cache"
                self.assertEqual(list(ref_cache.glob("*.part")), [])

                # 2. Valid small upload succeeds
                small_payload = b"RIFF" + b"\x00" * 1024
                ok_upload = UploadFile(file=io.BytesIO(small_payload), filename="small.wav")
                res = upload_ep(full_path="voice/small.wav", audio=ok_upload)
                self.assertTrue(Path(res["stored_file"]).is_file())
                self.assertEqual(Path(res["stored_file"]).read_bytes(), small_payload)
            finally:
                pipe.shutdown(wait=True)


class TestSecurityPathTraversalAndAuth(unittest.TestCase):
    def test_symlink_escape_outside_allowed_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as allowed_dir, tempfile.TemporaryDirectory() as outside_dir:
            outside_wav = Path(outside_dir) / "secret.wav"
            outside_wav.write_bytes(b"secret_audio")
            allowed_wav = Path(allowed_dir) / "legit.wav"
            allowed_wav.write_bytes(b"legit_audio")

            # Symlink inside allowed_dir pointing outside
            escape_link = Path(allowed_dir) / "escape.wav"
            os.symlink(outside_wav, escape_link)

            # Symlink directory inside allowed_dir pointing outside (for output_path test)
            escape_dir_link = Path(allowed_dir) / "escape_dir"
            os.symlink(outside_dir, escape_dir_link)

            # Legit symlink inside allowed_dir pointing to legit file inside allowed_dir
            internal_link = Path(allowed_dir) / "internal_alias.wav"
            os.symlink(allowed_wav, internal_link)

            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                backend_fn=lambda job, prep: np.full(1102, 0.1, dtype=np.float32),
            )
            try:
                app = server_mod.create_app(
                    profile="pc_16g",
                    pipeline=pipe,
                    data_root=allowed_dir,
                    allowed_roots=[allowed_dir],
                )
                v3_ep = _get_route_endpoint(app, "/v3/synthesize")
                v4_ep = _get_route_endpoint(app, "/v4/batch")

                # Symlink escape via audio_path -> 403
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(server_mod.SynthesisV3Request(text="逃逸测试", audio_path=str(escape_link)))
                self.assertEqual(ctx.exception.status_code, 403)

                # Symlink directory escape via output_path in /v4/batch -> rejected (ok=False, outside allowed roots)
                resp_v4 = v4_ep(
                    server_mod.BatchSynthesisRequest(
                        items=[
                            server_mod.BatchItemRequest(
                                job_id="out_escape",
                                text="输出逃逸",
                                audio_path=str(allowed_wav),
                                output_path=str(escape_dir_link / "pwned.wav"),
                            )
                        ]
                    )
                )
                self.assertEqual(resp_v4["failed"], 1)
                self.assertIn("outside allowed roots", resp_v4["results"][0]["error"])
                self.assertFalse((Path(outside_dir) / "pwned.wav").exists())

                # Internal symlink inside allowed_root -> allowed (200)
                resp_ok = v3_ep(server_mod.SynthesisV3Request(text="合法软链", audio_path=str(internal_link)))
                self.assertEqual(len(resp_ok["candidates"]), 1)
            finally:
                pipe.shutdown(wait=True)

    def test_non_loopback_startup_guard_and_bearer_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"fake_wav")
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                backend_fn=lambda job, prep: np.full(1102, 0.1, dtype=np.float32),
            )
            try:
                # 1. Non-loopback without allowed_roots or api_token -> ValueError
                with self.assertRaises(ValueError):
                    server_mod.validate_bind_security("0.0.0.0", [], None)
                with self.assertRaises(ValueError):
                    server_mod.validate_bind_security("0.0.0.0", [tmpdir], None)
                with self.assertRaises(ValueError):
                    server_mod.validate_bind_security("0.0.0.0", [], "secret-token")
                with self.assertRaises(ValueError):
                    server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir, host="0.0.0.0")

                # CLI main() also refuses non-loopback before loading model
                with self.assertRaises(SystemExit) as sys_ctx:
                    server_mod.main(["--host", "0.0.0.0", "--model-dir", tmpdir])
                self.assertNotEqual(sys_ctx.exception.code, 0)

                # 2. Loopback hosts pass with zero auth and no allowed_roots
                for lb in ("127.0.0.1", "localhost", "::1"):
                    server_mod.validate_bind_security(lb, [], None)

                # 3. Non-loopback WITH both allowed_roots and api_token succeeds and enforces Bearer auth
                app = server_mod.create_app(
                    profile="pc_16g",
                    pipeline=pipe,
                    data_root=tmpdir,
                    allowed_roots=[tmpdir],
                    host="0.0.0.0",
                    api_token="top-secret-token",
                )
                v3_ep = _get_route_endpoint(app, "/v3/synthesize")
                v4_ep = _get_route_endpoint(app, "/v4/batch")

                v3_req = server_mod.SynthesisV3Request(text="鉴权测试", audio_path=str(ref_wav))
                v4_req = server_mod.BatchSynthesisRequest(
                    items=[server_mod.BatchItemRequest(text="批量鉴权", audio_path=str(ref_wav))]
                )

                # Missing token -> 401
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(v3_req)
                self.assertEqual(ctx.exception.status_code, 401)
                with self.assertRaises(HTTPException) as ctx:
                    v4_ep(v4_req)
                self.assertEqual(ctx.exception.status_code, 401)

                # Wrong token -> 401
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(v3_req, authorization="Bearer wrong-token")
                self.assertEqual(ctx.exception.status_code, 401)
                with self.assertRaises(HTTPException) as ctx:
                    v4_ep(v4_req, authorization="Basic top-secret-token")
                self.assertEqual(ctx.exception.status_code, 401)

                # Non-ASCII Bearer token -> 401 (never 500 TypeError in hmac.compare_digest)
                with self.assertRaises(HTTPException) as ctx:
                    v3_ep(v3_req, authorization="Bearer 中文密钥🔑")
                self.assertEqual(ctx.exception.status_code, 401)
                with self.assertRaises(HTTPException) as ctx:
                    v4_ep(v4_req, authorization="Bearer 中文密钥🔑")
                self.assertEqual(ctx.exception.status_code, 401)

                # Valid Bearer token -> 200
                v3_resp = v3_ep(v3_req, authorization="Bearer top-secret-token")
                self.assertEqual(len(v3_resp["candidates"]), 1)
                v4_resp = v4_ep(v4_req, authorization="Bearer top-secret-token")
                self.assertEqual(v4_resp["succeeded"], 1)
            finally:
                pipe.shutdown(wait=True)


class TestFrontendWarningsPropagation(unittest.TestCase):
    def test_frontend_warnings_isolated_per_job_in_v3_and_v4(self) -> None:
        def mock_prefetch(job: DubbingJob) -> Dict[str, Any]:
            if "WARN" in job.text:
                return {"text": job.text, "frontend_warnings": [f"warn_for_{job.text}"]}
            return {"text": job.text, "frontend_warnings": []}

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"fake_wav")
            pipe = AsyncDubbingPipeline(
                profile="pc_16g",
                prefetch_fn=mock_prefetch,
                backend_fn=lambda job, prep: np.full(1102, 0.1, dtype=np.float32),
            )
            try:
                app = server_mod.create_app(profile="pc_16g", pipeline=pipe, data_root=tmpdir)
                v3_ep = _get_route_endpoint(app, "/v3/synthesize")
                v4_ep = _get_route_endpoint(app, "/v4/batch")

                # /v3 with warning
                r_warn = v3_ep(server_mod.SynthesisV3Request(text="WARN_A", audio_path=str(ref_wav), n=2))
                self.assertEqual(r_warn["frontend_warnings"], ["warn_for_WARN_A"])
                self.assertEqual(r_warn["candidates"][0]["frontend_warnings"], ["warn_for_WARN_A"])
                self.assertEqual(r_warn["candidates"][0]["save_evidence"]["frontend_warnings"], ["warn_for_WARN_A"])

                # /v3 clean request immediately after must have zero warnings (no leakage)
                r_clean = v3_ep(server_mod.SynthesisV3Request(text="CLEAN_B", audio_path=str(ref_wav), n=1))
                self.assertEqual(r_clean["frontend_warnings"], [])
                self.assertEqual(r_clean["candidates"][0]["frontend_warnings"], [])

                # /v4 batch with mixed warned and clean items
                r_batch = v4_ep(
                    server_mod.BatchSynthesisRequest(
                        items=[
                            server_mod.BatchItemRequest(job_id="b0", text="CLEAN_0", audio_path=str(ref_wav)),
                            server_mod.BatchItemRequest(job_id="b1", text="WARN_1", audio_path=str(ref_wav)),
                            server_mod.BatchItemRequest(job_id="b2", text="CLEAN_2", audio_path=str(ref_wav)),
                        ]
                    )
                )
                self.assertEqual(r_batch["results"][0]["frontend_warnings"], [])
                self.assertEqual(r_batch["results"][1]["frontend_warnings"], ["warn_for_WARN_1"])
                self.assertEqual(r_batch["results"][2]["frontend_warnings"], [])
                self.assertEqual(r_batch["frontend_warnings"], ["warn_for_WARN_1"])
            finally:
                pipe.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
