import asyncio
import importlib
import io
import json
import logging
import os
import sys
import tempfile
import threading
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy  # noqa: F401 - preload so patch.dict(sys.modules) does not trigger reload warnings

from tools.memory_manager import (
    LogBufferFlusher,
    MemoryWatchdog,
    MetricsRotator,
    SlidingWindowBuffer,
    StreamingJSONWriter,
    enable_unbuffered_logging,
    safe_env_float,
    safe_env_int,
)


def _load_daemon_module():
    """Import tools.agi_self_evolution_daemon with sibling module stubs."""
    stub_center = types.ModuleType("tools.trusted_joint_agi_quantum_center")
    stub_center.run_center = lambda **kwargs: (Path("unused.json"), Path("unused.md"))

    stub_chat = types.ModuleType("tools.trusted_local_agi_chat")
    stub_chat._http_json = lambda *args, **kwargs: {}
    stub_chat._start_local_server = lambda *args, **kwargs: None
    stub_chat._wait_server_ready = lambda *args, **kwargs: True

    module_name = "tools.agi_self_evolution_daemon"
    with mock.patch.dict(
        sys.modules,
        {
            "tools.trusted_joint_agi_quantum_center": stub_center,
            "tools.trusted_local_agi_chat": stub_chat,
        },
    ):
        sys.modules.pop(module_name, None)
        return importlib.import_module(module_name)


def _load_evolution_system_module(workdir: Path, env_overrides: dict):
    """Import evolution_system cleanly inside `workdir` with external deps stubbed."""
    stub_dotenv = types.ModuleType("dotenv")
    stub_dotenv.load_dotenv = lambda *args, **kwargs: None

    stub_google = types.ModuleType("google")
    stub_genai = types.ModuleType("google.genai")
    stub_genai.Client = lambda **kwargs: None
    stub_genai_types = types.ModuleType("google.genai.types")
    stub_genai_types.GenerateContentConfig = lambda **kwargs: None
    stub_genai.types = stub_genai_types
    stub_google.genai = stub_genai

    stub_docker = types.ModuleType("docker")

    def _no_docker():
        raise RuntimeError("docker unavailable in test")

    stub_docker.from_env = _no_docker

    stub_aiofiles = types.ModuleType("aiofiles")

    stub_h2q = types.ModuleType("h2q_project")
    stub_h2q.__path__ = []
    stub_das_core = types.ModuleType("h2q_project.das_core")
    stub_das_core.DASCore = object
    stub_das_core.create_das_based_architecture = lambda dim=256: None

    stub_m24 = types.ModuleType("m24_protocol")
    stub_m24.apply_m24_wrapper = lambda x: x

    stub_das_agi = types.ModuleType("das_agi_autonomous_system")
    stub_das_agi.get_das_agi_system = lambda dimension=256: None

    saved_cwd = os.getcwd()
    saved_handlers = list(logging.root.handlers)
    os.chdir(workdir)
    try:
        with mock.patch.dict(os.environ, env_overrides, clear=False), mock.patch.dict(
            sys.modules,
            {
                "dotenv": stub_dotenv,
                "google": stub_google,
                "google.genai": stub_genai,
                "google.genai.types": stub_genai_types,
                "docker": stub_docker,
                "aiofiles": stub_aiofiles,
                "h2q_project": stub_h2q,
                "h2q_project.das_core": stub_das_core,
                "m24_protocol": stub_m24,
                "das_agi_autonomous_system": stub_das_agi,
            },
        ):
            sys.modules.pop("evolution_system", None)
            mod = importlib.import_module("evolution_system")
    finally:
        os.chdir(saved_cwd)
        for handler in list(logging.root.handlers):
            if handler not in saved_handlers:
                logging.root.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass
    return mod


class _FakeStreamResponse:
    def __init__(self, lines):
        self._lines = list(lines)
        self.consumed_count = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            self.consumed_count += 1
            yield line


class SlidingWindowBufferTests(unittest.TestCase):
    def test_keeps_recent_entries_and_counts_dropped_without_archive_dir(self):
        buf = SlidingWindowBuffer(max_size=3)
        for idx in range(5):
            buf.append({"idx": idx})

        self.assertEqual([item["idx"] for item in buf.get_all()], [2, 3, 4])
        stats = buf.get_stats()
        self.assertEqual(stats["evicted_count"], 2)
        self.assertEqual(stats["archived_count"], 0)
        self.assertEqual(stats["dropped_count"], 2)
        self.assertEqual(buf.archived_count, 0)

    def test_rejects_invalid_max_size(self):
        for bad in (0, -3, True, False, 2.5, "3"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for max_size={bad!r}"):
                SlidingWindowBuffer(max_size=bad)

    def test_archives_oldest_items_to_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_dir = Path(tmp) / "arch"
            buf = SlidingWindowBuffer(max_size=2, archive_dir=archive_dir)
            for idx in range(4):
                buf.append({"idx": idx})

            self.assertEqual([item["idx"] for item in buf.get_all()], [2, 3])
            stats = buf.get_stats()
            self.assertEqual(stats["evicted_count"], 2)
            self.assertEqual(stats["archived_count"], 2)
            self.assertEqual(stats["dropped_count"], 0)
            archived_files = sorted(archive_dir.glob("archived_item_*.json"))
            self.assertEqual(len(archived_files), 2)
            archived_idxs = [json.loads(p.read_text(encoding="utf-8"))["idx"] for p in archived_files]
            self.assertEqual(archived_idxs, [0, 1])

    def test_archive_failure_increments_dropped_not_archived(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_dir = Path(tmp) / "arch"
            buf = SlidingWindowBuffer(max_size=2, archive_dir=archive_dir)
            buf.append({"idx": 0})
            buf.append({"idx": 1})

            with mock.patch.object(buf, "_archive_item", side_effect=OSError("disk full")):
                buf.append({"idx": 2})

            stats = buf.get_stats()
            self.assertEqual(stats["evicted_count"], 1)
            self.assertEqual(stats["archived_count"], 0)
            self.assertEqual(stats["dropped_count"], 1)
            self.assertEqual([item["idx"] for item in buf.get_all()], [1, 2])

    def test_restart_does_not_overwrite_existing_archived_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_dir = Path(tmp) / "arch"
            buf1 = SlidingWindowBuffer(max_size=1, archive_dir=archive_dir)
            buf1.append({"run": 1, "idx": 0})
            buf1.append({"run": 1, "idx": 1})

            buf2 = SlidingWindowBuffer(max_size=1, archive_dir=archive_dir)
            buf2.append({"run": 2, "idx": 0})
            buf2.append({"run": 2, "idx": 1})
            buf2.append({"run": 2, "idx": 2})

            files = sorted(archive_dir.glob("archived_item_*.json"))
            self.assertEqual([f.name for f in files], [
                "archived_item_000000.json",
                "archived_item_000001.json",
                "archived_item_000002.json",
            ])
            payloads = [json.loads(f.read_text(encoding="utf-8")) for f in files]
            self.assertEqual(payloads, [
                {"run": 1, "idx": 0},
                {"run": 2, "idx": 0},
                {"run": 2, "idx": 1},
            ])


class MetricsRotatorTests(unittest.TestCase):
    def test_rejects_invalid_limits(self):
        for bad in (0, -1, True, False, 1.5):
            with self.assertRaises(ValueError):
                MetricsRotator(max_records=bad)
            with self.assertRaises(ValueError):
                MetricsRotator(max_records=5, checkpoint_size=bad)

    def test_lazy_mkdir_and_trims_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "nested" / "reports"
            rotator = MetricsRotator(max_records=3, checkpoint_size=2, checkpoint_dir=ckpt_dir)
            self.assertFalse(ckpt_dir.exists())

            for idx in range(5):
                rotator.append({"idx": idx})

            self.assertTrue(ckpt_dir.exists())
            self.assertEqual([item["idx"] for item in rotator.get_records()], [2, 3, 4])
            self.assertTrue(sorted(ckpt_dir.glob("metrics_checkpoint_*.json")))

    def test_multiple_same_second_checkpoints_never_collide_or_lose_records(self):
        fixed_dt = datetime(2026, 12, 21, 1, 2, 3, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpts"
            rotator = MetricsRotator(max_records=10, checkpoint_size=2, checkpoint_dir=ckpt_dir)
            written = []
            with mock.patch("tools.memory_manager.datetime") as mock_dt:
                mock_dt.now.return_value = fixed_dt
                for idx in range(6):
                    path = rotator.append({"idx": idx})
                    if path is not None:
                        written.append(path)

            self.assertEqual(len(written), 3)
            self.assertEqual(len(set(written)), 3)
            recovered = []
            for path in sorted(ckpt_dir.glob("metrics_checkpoint_*.json")):
                recovered.extend(item["idx"] for item in json.loads(path.read_text(encoding="utf-8")))
            self.assertEqual(recovered, [0, 1, 2, 3, 4, 5])

    def test_failed_checkpoint_write_does_not_reset_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            rotator = MetricsRotator(max_records=5, checkpoint_size=2, checkpoint_dir=Path(tmp))
            with mock.patch("tools.memory_manager._atomic_write_json", side_effect=OSError("io error")):
                self.assertIsNone(rotator.append({"idx": 0}))
                self.assertIsNone(rotator.append({"idx": 1}))

            stats = rotator.get_stats()
            self.assertEqual(stats["new_since_checkpoint"], 2)
            self.assertEqual(stats["checkpoint_idx"], 0)

    def test_load_existing_and_get_tail_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            rotator = MetricsRotator(max_records=3, checkpoint_size=2, checkpoint_dir=Path(tmp))
            rotator.load_existing([{"idx": i} for i in range(5)])
            self.assertEqual([r["idx"] for r in rotator.get_records()], [2, 3, 4])
            self.assertEqual([r["idx"] for r in rotator.get_tail_records(2)], [3, 4])
            self.assertEqual(rotator.get_tail_records(0), [])
            with self.assertRaises(ValueError):
                rotator.get_tail_records(True)


class StreamingJSONWriterTests(unittest.TestCase):
    def test_writes_iterable_array_and_escapes_keys_and_creates_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "a" / "b" / "daily.json"
            weird_key = 'quote"slash\\new\nline'
            with StreamingJSONWriter(out, mode="w") as writer:
                writer.write_key_value("meta", {"ok": True})
                writer.write_key_value(weird_key, "value")
                writer.write_iterable_array("rounds", ({"id": i} for i in range(3)))

            content = out.read_text(encoding="utf-8")
            self.assertIn('"rounds": [{"id":0},{"id":1},{"id":2}]', content)
            parsed = json.loads(content)
            self.assertEqual(parsed[weird_key], "value")
            self.assertEqual(parsed["rounds"], [{"id": 0}, {"id": 1}, {"id": 2}])

    def test_rejects_append_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                StreamingJSONWriter(Path(tmp) / "x.json", mode="a")

    def test_exception_in_context_does_not_append_closing_brace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fail.json"
            with self.assertRaises(RuntimeError):
                with StreamingJSONWriter(out, mode="w") as writer:
                    writer.write_key_value("ok", True)
                    raise RuntimeError("boom")

            content = out.read_text(encoding="utf-8")
            self.assertFalse(content.rstrip().endswith("}"))
            with self.assertRaises(json.JSONDecodeError):
                json.loads(content)

    def test_serialization_failure_marks_failed_and_skips_closing_brace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ser_fail.json"
            writer = StreamingJSONWriter(out, mode="w")
            with self.assertRaises(TypeError):
                with writer:
                    writer.write_key_value("bad", object())

            self.assertTrue(writer._failed)
            content = out.read_text(encoding="utf-8")
            self.assertFalse(content.rstrip().endswith("}"))


class HelpersAndWatchdogTests(unittest.TestCase):
    def test_safe_env_int_and_float(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("H2Q_TEST_INT", None)
            os.environ.pop("H2Q_TEST_FLT", None)
            self.assertEqual(safe_env_int("H2Q_TEST_INT", 42), 42)
            self.assertEqual(safe_env_float("H2Q_TEST_FLT", 3.5), 3.5)

        for bad in ("abc", "3.5", "", "0", "-5", "999"):
            with mock.patch.dict(os.environ, {"H2Q_TEST_INT": bad}, clear=False):
                with self.assertLogs("tools.memory_manager", level="WARNING"):
                    self.assertEqual(
                        safe_env_int("H2Q_TEST_INT", 10, min_value=1, max_value=100),
                        10,
                    )
        with mock.patch.dict(os.environ, {"H2Q_TEST_INT": "25"}, clear=False):
            self.assertEqual(safe_env_int("H2Q_TEST_INT", 10, min_value=1, max_value=100), 25)

        for bad in ("oops", "nan", "inf", "-inf", "0.0", "200.0"):
            with mock.patch.dict(os.environ, {"H2Q_TEST_FLT": bad}, clear=False):
                with self.assertLogs("tools.memory_manager", level="WARNING"):
                    self.assertEqual(
                        safe_env_float("H2Q_TEST_FLT", 5.0, min_value=0.1, max_value=100.0),
                        5.0,
                    )

    def test_flusher_and_watchdog_validation_and_monotonic(self):
        for bad in (0, -1.0, True, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                LogBufferFlusher(flush_interval=bad)
            with self.assertRaises(ValueError):
                MemoryWatchdog(warn_mb=bad, critical_mb=100.0)
            with self.assertRaises(ValueError):
                MemoryWatchdog(warn_mb=10.0, critical_mb=100.0, check_interval=bad)
        with self.assertRaises(ValueError):
            MemoryWatchdog(warn_mb=200.0, critical_mb=100.0)

        with mock.patch("tools.memory_manager.time.monotonic", side_effect=[10.0, 12.0, 16.0]):
            flusher = LogBufferFlusher(flush_interval=5.0)
            with mock.patch.object(flusher, "flush") as mock_flush:
                self.assertFalse(flusher.maybe_flush())
                self.assertTrue(flusher.maybe_flush())
                mock_flush.assert_called_once()

        with mock.patch("tools.memory_manager.time.monotonic", side_effect=[100.0, 110.0, 131.0]):
            watchdog = MemoryWatchdog(warn_mb=500.0, critical_mb=1000.0, check_interval=30.0)
            self.assertEqual(watchdog.check_and_warn(), {"checked": False})
            fake_psutil = types.ModuleType("psutil")
            fake_proc = mock.Mock()
            fake_proc.memory_info.return_value = types.SimpleNamespace(rss=600 * 1024 * 1024)
            fake_psutil.Process = mock.Mock(return_value=fake_proc)
            with mock.patch.dict(sys.modules, {"psutil": fake_psutil}):
                with self.assertLogs("tools.memory_manager", level="WARNING"):
                    res = watchdog.check_and_warn()
            self.assertTrue(res["checked"])
            self.assertEqual(res["status"], "warn")

        # Failing psutil call must NOT advance last_check.
        with mock.patch("tools.memory_manager.time.monotonic", side_effect=[200.0, 231.0, 232.0]):
            watchdog = MemoryWatchdog(warn_mb=500.0, critical_mb=1000.0, check_interval=30.0)
            fake_psutil = types.ModuleType("psutil")
            fake_psutil.Process = mock.Mock(side_effect=RuntimeError("proc error"))
            with mock.patch.dict(sys.modules, {"psutil": fake_psutil}):
                res_err = watchdog.check_and_warn()
            self.assertFalse(res_err["checked"])
            self.assertEqual(watchdog.last_check, 200.0)

    def test_flusher_flush_does_not_recurse_into_logging(self):
        class _BrokenHandler(logging.Handler):
            def emit(self, record):
                raise AssertionError("flush() must not re-enter logging")

            def flush(self):
                raise OSError("broken pipe")

        handler = _BrokenHandler()
        logging.root.addHandler(handler)
        stderr_buf = io.StringIO()
        try:
            with mock.patch.object(sys, "stderr", stderr_buf):
                LogBufferFlusher.flush()
        finally:
            logging.root.removeHandler(handler)
        self.assertIn("broken pipe", stderr_buf.getvalue())

    def test_flusher_thread_safety(self):
        flusher = LogBufferFlusher(flush_interval=0.001)
        errors = []

        def worker():
            try:
                for _ in range(25):
                    flusher.maybe_flush()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_enable_unbuffered_logging_preserves_stdout_and_file_handler(self):
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            fh = logging.FileHandler(Path(tmp) / "test.log")
            original_stream = fh.stream
            logging.root.addHandler(fh)
            try:
                with mock.patch.object(sys, "stdout", fake_stdout), mock.patch.object(
                    sys, "stderr", fake_stderr
                ):
                    enable_unbuffered_logging()
                    self.assertIs(sys.stdout, fake_stdout)
                    self.assertIs(sys.stderr, fake_stderr)
                    self.assertIs(fh.stream, original_stream)
            finally:
                logging.root.removeHandler(fh)
                fh.close()


class EvolutionSystemTests(unittest.TestCase):
    def test_bad_env_vars_do_not_crash_import_and_no_eager_reports_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            proj = workdir / "proj"
            proj.mkdir()
            (proj / ".git").mkdir()
            mod = _load_evolution_system_module(
                workdir,
                {
                    "PROJECT_ROOT": str(proj),
                    "MAX_METRICS_MEMORY": "bad",
                    "MAX_STATE_METRICS": "-5",
                    "LOG_FLUSH_INTERVAL": "nan",
                    "DOCKER_STOP_TIMEOUT": "oops",
                    "LOG_LEVEL": "NOT_A_REAL_LEVEL",
                },
            )
            self.assertEqual(mod.Config.MAX_METRICS_MEMORY, 1000)
            self.assertEqual(mod.Config.MAX_STATE_METRICS, 100)
            self.assertEqual(mod.Config.LOG_FLUSH_INTERVAL, 5.0)
            self.assertEqual(mod.Config.DOCKER_STOP_TIMEOUT, 20.0)
            self.assertFalse((workdir / "reports").exists())
            self.assertFalse((workdir / "evolution.log").exists())

    def test_unspliced_status_extract_json_process_and_exec_local_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            proj = workdir / "proj"
            proj.mkdir()
            (proj / ".git").mkdir()
            mod = _load_evolution_system_module(workdir, {"PROJECT_ROOT": str(proj)})

            nexus = object.__new__(mod.H2QNexus)
            nexus.das_agi_system = None
            self.assertIn("error", nexus.get_das_agi_status())
            nexus.das_agi_system = types.SimpleNamespace(get_system_status=lambda: {"alive": True})
            self.assertEqual(nexus.get_das_agi_status(), {"alive": True})

            self.assertEqual(nexus._extract_json('```json\n{"a": 1}\n```'), {"a": 1})
            self.assertEqual(nexus._extract_json('prefix {"b": 2} suffix'), {"b": 2})
            self.assertIsNone(nexus._extract_json("not json at all"))

            # Verify process() works even inside an active event loop.
            async def _fake_cycle(prompt):
                return {"echo": prompt}

            class _FakeNexus:
                async def run_das_cycle(self, prompt):
                    return await _fake_cycle(prompt)

            with mock.patch.object(mod, "H2QNexus", _FakeNexus):
                self.assertEqual(mod.process("outside"), {"echo": "outside"})

                async def _call_inside():
                    return mod.process("inside")

                self.assertEqual(asyncio.run(_call_inside()), {"echo": "inside"})

            # Verify local_inference uses create_subprocess_exec (no shell injection).
            captured_args = []

            class _FakeProc:
                returncode = 0

                async def communicate(self):
                    return b"ok-out", b""

            async def _fake_exec(*args, **kwargs):
                captured_args.append(args)
                return _FakeProc()

            nexus.docker_available = True
            with mock.patch.object(mod.asyncio, "create_subprocess_exec", side_effect=_fake_exec):
                out = asyncio.run(nexus.local_inference('hello"; rm -rf / #'))
            self.assertEqual(out, "ok-out")
            self.assertEqual(captured_args[0][0], "docker")
            self.assertEqual(captured_args[0][-1], 'hello"; rm -rf / #')

    def test_startup_trim_archives_dropped_metrics_before_truncating(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            proj = workdir / "proj"
            proj.mkdir()
            (proj / ".git").mkdir()
            state_path = workdir / "evo_state.json"
            original = [{"idx": i} for i in range(10)]
            state_path.write_text(
                json.dumps({"generation": 1, "das_metrics": original}),
                encoding="utf-8",
            )
            mod = _load_evolution_system_module(
                workdir,
                {
                    "PROJECT_ROOT": str(proj),
                    "MAX_METRICS_MEMORY": "20",
                    "MAX_STATE_METRICS": "4",
                },
            )
            saved_cwd = os.getcwd()
            os.chdir(workdir)
            try:
                nexus = mod.H2QNexus()
            finally:
                os.chdir(saved_cwd)

            saved_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual([m["idx"] for m in saved_state["das_metrics"]], [6, 7, 8, 9])
            ckpts = sorted((workdir / "reports").glob("metrics_checkpoint_*.json"))
            self.assertEqual(len(ckpts), 1)
            archived = json.loads(ckpts[0].read_text(encoding="utf-8"))
            self.assertEqual([m["idx"] for m in archived], [0, 1, 2, 3, 4, 5])
            self.assertEqual(len(nexus.metrics_rotator.get_records()), 10)

    def test_startup_trim_preserves_state_file_when_archival_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            proj = workdir / "proj"
            proj.mkdir()
            (proj / ".git").mkdir()
            state_path = workdir / "evo_state.json"
            original = [{"idx": i} for i in range(8)]
            state_path.write_text(
                json.dumps({"generation": 1, "das_metrics": original}),
                encoding="utf-8",
            )
            mod = _load_evolution_system_module(
                workdir,
                {
                    "PROJECT_ROOT": str(proj),
                    "MAX_METRICS_MEMORY": "20",
                    "MAX_STATE_METRICS": "3",
                },
            )
            saved_cwd = os.getcwd()
            os.chdir(workdir)
            try:
                with mock.patch.object(
                    mod.MetricsRotator,
                    "checkpoint_records",
                    return_value=None,
                ):
                    mod.H2QNexus()
            finally:
                os.chdir(saved_cwd)

            saved_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual([m["idx"] for m in saved_state["das_metrics"]], list(range(8)))

    def test_shutdown_stops_docker_before_cancelling_logs_and_kills_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            proj = workdir / "proj"
            proj.mkdir()
            (proj / ".git").mkdir()
            mod = _load_evolution_system_module(workdir, {"PROJECT_ROOT": str(proj)})
            nexus = object.__new__(mod.H2QNexus)
            nexus.log_flusher = LogBufferFlusher(flush_interval=10.0)
            nexus._update_task_gates = lambda: None
            nexus.math_bridge = None

            events = []
            orig_sleep = asyncio.sleep

            class _FakeStream:
                def __init__(self, lines, tag):
                    self._lines = list(lines)
                    self._tag = tag

                async def readline(self):
                    if self._lines:
                        await orig_sleep(0.02)
                        line = self._lines.pop(0)
                        events.append(f"log:{self._tag}:{line.decode().strip()}")
                        return line
                    await orig_sleep(0.05)
                    return b""

            class _FakeLifeProc:
                def __init__(self, stream_lines, hang_on_wait=False):
                    self.stdout = _FakeStream(stream_lines, "out")
                    self.stderr = _FakeStream([], "err")
                    self.returncode = None
                    self._hang_on_wait = hang_on_wait

                async def wait(self):
                    events.append("life_wait")
                    if self._hang_on_wait:
                        await orig_sleep(10)
                    self.returncode = 0
                    return 0

                def terminate(self):
                    events.append("life_terminate")
                    if not self._hang_on_wait:
                        self.returncode = -15

                def kill(self):
                    events.append("life_kill")
                    self._hang_on_wait = False
                    self.returncode = -9

            class _FakeStopProc:
                def __init__(self, hang=False):
                    self.returncode = None
                    self._hang = hang

                async def wait(self):
                    events.append("docker_stop_wait")
                    if self._hang:
                        await orig_sleep(10)
                    self.returncode = 0
                    return 0

                def kill(self):
                    events.append("stop_kill")
                    self._hang = False
                    self.returncode = -9

            async def _run_case(mode="ok"):
                events.clear()
                orig_wait_for = asyncio.wait_for

                async def _cancel_sleep(_sec):
                    await orig_sleep(0.005)
                    raise asyncio.CancelledError()

                async def _fast_wait_for(coro, timeout):
                    return await orig_wait_for(coro, timeout=min(timeout, 0.05))

                async def _fake_subproc(*args, **kwargs):
                    if len(args) > 1 and args[1] == "run":
                        events.append("docker_run")
                        return _FakeLifeProc(
                            [b"shutdown-log\n"],
                            hang_on_wait=(mode == "timeout"),
                        )
                    events.append("docker_stop_start")
                    if mode == "error":
                        raise OSError("docker missing")
                    return _FakeStopProc(hang=(mode == "timeout"))

                with mock.patch.object(mod.Config, "INFERENCE_MODE", "local"), mock.patch.object(
                    mod.asyncio,
                    "create_subprocess_exec",
                    side_effect=_fake_subproc,
                ), mock.patch.object(
                    mod.asyncio, "sleep", side_effect=_cancel_sleep
                ), mock.patch.object(
                    mod.asyncio, "wait_for", side_effect=_fast_wait_for
                ):
                    with self.assertRaises(asyncio.CancelledError):
                        await nexus.run()

            asyncio.run(_run_case(mode="ok"))
            self.assertIn("docker_stop_start", events)
            self.assertIn("docker_stop_wait", events)
            self.assertIn("log:out:shutdown-log", events)
            self.assertLess(events.index("docker_stop_start"), events.index("log:out:shutdown-log"))

            asyncio.run(_run_case(mode="error"))
            self.assertIn("life_terminate", events)

            asyncio.run(_run_case(mode="timeout"))
            self.assertIn("stop_kill", events)
            self.assertIn("life_terminate", events)
            self.assertIn("life_kill", events)


class DaemonTests(unittest.TestCase):
    def test_deepseek_stream_chat_truncation_and_zero_limit_semantics(self):
        daemon = _load_daemon_module()

        # Non-empty stream with limit < total: stops early and sets truncated=True.
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"hello "}}]}',
            'data: {"choices":[{"delta":{"content":"world!"}}]}',
            'data: {"choices":[{"delta":{"content":"EXTRA"}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6}}',
            "data: [DONE]",
        ]
        fake_resp = _FakeStreamResponse(sse_lines)
        with mock.patch.object(daemon.requests, "post", return_value=fake_resp):
            res = daemon._deepseek_stream_chat("k", "http://x", "m", "p", 0.2, 64, max_response_chars=8)
        self.assertTrue(res["ok"])
        self.assertEqual(res["text"], "hello wo")
        self.assertTrue(res["truncated"])
        self.assertEqual(fake_resp.consumed_count, 2)

        # Exact boundary: len == max_response_chars with no extra delta -> truncated=False.
        exact_lines = [
            'data: {"choices":[{"delta":{"content":"12345"}}]}',
            'data: {"choices":[]}',
            "data: [DONE]",
        ]
        fake_exact = _FakeStreamResponse(exact_lines)
        with mock.patch.object(daemon.requests, "post", return_value=fake_exact):
            res = daemon._deepseek_stream_chat("k", "http://x", "m", "p", 0.2, 64, max_response_chars=5)
        self.assertTrue(res["ok"])
        self.assertEqual(res["text"], "12345")
        self.assertFalse(res["truncated"])

        # max_response_chars == 0 with empty stream -> truncated=False.
        empty_lines = [
            'data: {"choices":[{"delta":{"content":""}}]}',
            "data: [DONE]",
        ]
        fake_empty = _FakeStreamResponse(empty_lines)
        with mock.patch.object(daemon.requests, "post", return_value=fake_empty):
            res = daemon._deepseek_stream_chat("k", "http://x", "m", "p", 0.2, 64, max_response_chars=0)
        self.assertFalse(res["ok"])
        self.assertEqual(res["text"], "")
        self.assertFalse(res["truncated"])

        # max_response_chars == 0 with non-empty stream -> truncated=True and breaks immediately.
        nonempty_zero = _FakeStreamResponse(sse_lines)
        with mock.patch.object(daemon.requests, "post", return_value=nonempty_zero):
            res = daemon._deepseek_stream_chat("k", "http://x", "m", "p", 0.2, 64, max_response_chars=0)
        self.assertFalse(res["ok"])
        self.assertEqual(res["text"], "")
        self.assertTrue(res["truncated"])
        self.assertEqual(nonempty_zero.consumed_count, 1)

        # Empty choices[], delta=None, and content=None chunks must not crash.
        weird_lines = [
            'data: {"choices":[]}',
            'data: {"choices":[{"delta":null}]}',
            'data: {"choices":[{"delta":{"content":null}}]}',
            'data: {"choices":[{"delta":{"content":"safe"}}]}',
            "data: [DONE]",
        ]
        fake_weird = _FakeStreamResponse(weird_lines)
        with mock.patch.object(daemon.requests, "post", return_value=fake_weird):
            res = daemon._deepseek_stream_chat("k", "http://x", "m", "p", 0.2, 64, max_response_chars=100)
        self.assertTrue(res["ok"])
        self.assertEqual(res["text"], "safe")
        self.assertFalse(res["truncated"])

    def test_skip_trust_check_creates_reports_and_fallback_not_success(self):
        daemon = _load_daemon_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(daemon, "ROOT", root):
                daemon.get_trust_payload("quick", True, 60, False, skip_trust_check=True)
                self.assertTrue((root / "reports").is_dir())

                # Multiple same-second round reports & alerts get unique filenames.
                p1 = daemon.write_round_report({"round_id": 1, "success": False, "entries": []}, {}, None)
                p2 = daemon.write_round_report({"round_id": 2, "success": False, "entries": []}, {}, None)
                a1 = daemon.write_alert({"round_id": 1, "success": False, "entries": []})
                a2 = daemon.write_alert({"round_id": 2, "success": False, "entries": []})
                self.assertNotEqual(p1, p2)
                self.assertNotEqual(a1, a2)

        # Fallback template must NOT count as nonempty/success.
        with mock.patch.object(daemon, "_post_chat", side_effect=OSError("down")), mock.patch.object(
            daemon, "_post_generate", side_effect=OSError("down")
        ):
            fb = daemon.adaptive_infer("http://127.0.0.1:8000", "test", 32, 0.2)
        self.assertTrue(fb["is_fallback"])

        cfg = {
            "provider": "none",
            "model": "m",
            "base_url": "http://x",
            "key_file": "unused",
            "temperature": 0.2,
            "max_tokens": 32,
            "max_calls_per_round": 0,
            "max_tokens_total": 0,
            "max_tokens_per_round": 0,
            "fallback_on_local_failure": False,
            "retries": 0,
            "retry_backoff_seconds": 0.0,
            "retry_backoff_max_seconds": 0.0,
            "max_response_chars": 32768,
        }
        with mock.patch.object(daemon, "adaptive_infer", return_value=fb):
            rnd = daemon.run_round(
                base_url="http://127.0.0.1:8000",
                round_id=1,
                max_tokens=32,
                temperature=0.2,
                assist_cfg=cfg,
                traffic_state={"calls_total": 0, "calls_this_round": 0, "tokens_total": 0, "tokens_this_round": 0},
                goal_mode="basic",
                external_goals=[],
                external_goal_limit=0,
                min_overall_success_ratio=0.5,
                min_core_success_ratio=0.5,
            )
        self.assertFalse(rnd["success"])
        self.assertTrue(all(e["is_fallback"] for e in rnd["entries"]))
        self.assertEqual(rnd["nonempty_count"], 0)

    def test_external_assist_surfaces_truncation(self):
        daemon = _load_daemon_module()
        cfg = {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "base_url": "http://x",
            "key_file": "unused",
            "temperature": 0.2,
            "max_tokens": 64,
            "max_calls_per_round": 5,
            "max_tokens_total": 10000,
            "max_tokens_per_round": 10000,
            "retries": 2,
            "retry_backoff_seconds": 0.0,
            "retry_backoff_max_seconds": 0.0,
            "max_response_chars": 0,
        }
        traffic = {"calls_total": 0, "calls_this_round": 0, "tokens_total": 0, "tokens_this_round": 0}
        with mock.patch.object(daemon, "_read_deepseek_api_key", return_value="sk-test"), mock.patch.object(
            daemon,
            "_deepseek_stream_chat",
            return_value={
                "ok": False,
                "text": "",
                "total_tokens": 3,
                "model": "deepseek-chat",
                "truncated": True,
            },
        ) as mock_chat:
            with self.assertLogs(daemon.__name__, level="WARNING"):
                out = daemon._external_assist("hello", cfg, traffic)

        self.assertEqual(mock_chat.call_count, 1)
        self.assertFalse(out["ok"])
        self.assertTrue(out["truncated"])
        self.assertEqual(out["reason"], "assist-response-truncated")

        # Also verify run_round surfaces assist["truncated"] in runtime metadata.
        traffic2 = {"calls_total": 0, "calls_this_round": 0, "tokens_total": 0, "tokens_this_round": 0}
        with mock.patch.object(
            daemon,
            "_external_assist",
            return_value={
                "enabled": True,
                "ok": True,
                "text": "partial advice",
                "reason": "",
                "model": "deepseek-chat",
                "total_tokens": 12,
                "truncated": True,
            },
        ), mock.patch.object(
            daemon,
            "adaptive_infer",
            return_value={"text": "effective local answer text", "_route": "chat", "status": "ok"},
        ):
            rnd = daemon.run_round(
                base_url="http://127.0.0.1:8000",
                round_id=1,
                max_tokens=64,
                temperature=0.2,
                assist_cfg=cfg,
                traffic_state=traffic2,
                goal_mode="basic",
                external_goals=[],
                external_goal_limit=0,
                min_overall_success_ratio=0.5,
                min_core_success_ratio=0.5,
            )
        self.assertTrue(rnd["entries"][0]["runtime"]["assist"]["truncated"])

    def test_write_daily_report_preserves_exact_totals_and_labels_window(self):
        daemon = _load_daemon_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agg = daemon._new_aggregate_stats()
            retained = []
            for round_id in range(1, 66):
                success = round_id not in (1, 20, 65)
                payload = {
                    "round_id": round_id,
                    "success": success,
                    "nonempty_count": 3 if success else 1,
                    "entries": [
                        {
                            "prompt": "p",
                            "assistant": "ok",
                            "nonempty": True,
                            "runtime": {
                                "route": "chat",
                                "assist": {
                                    "enabled": True,
                                    "ok": round_id != 2,
                                    "reason": "ok" if round_id != 2 else "assist-timeout",
                                    "tokens": 10,
                                    "truncated": round_id in (3, 64),
                                },
                            },
                        }
                    ],
                }
                daemon._update_aggregate_stats(agg, payload)
                if round_id > 15:
                    retained.append(payload)

            with mock.patch.object(daemon, "ROOT", root):
                out_json, out_md = daemon.write_daily_report(
                    retained,
                    trust_summary={"trust_score": 0.9, "trusted_ready": True},
                    trust_report=None,
                    alert_files=[root / "reports" / "alert_65.json"],
                    aggregate=agg,
                    dropped_alerts=2,
                )

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["round_count"], 65)
            self.assertEqual(data["meta"]["success_rounds"], 62)
            self.assertEqual(data["meta"]["failed_rounds"], 3)
            self.assertEqual(data["meta"]["retained_rounds_in_memory"], 50)
            self.assertEqual(data["meta"]["dropped_alerts"], 2)
            self.assertEqual(data["assist_summary"]["enabled_calls"], 65)
            self.assertEqual(data["assist_summary"]["success_calls"], 64)
            self.assertEqual(data["assist_summary"]["total_tokens"], 650)
            self.assertEqual(data["assist_summary"]["truncated_calls"], 2)
            self.assertEqual(len(data["rounds"]), 50)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("Rounds: `65` | Success: `62` | Failed: `3`", md)
            self.assertIn("recent retained window: 50 of 65 rounds", md)
            self.assertIn("truncated=`2`", md)
            self.assertIn("Dropped older alerts from retained window: `2`", md)

    def test_main_fail_on_empty_survives_round_eviction_and_bounds_alerts(self):
        daemon = _load_daemon_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            call_counter = {"n": 0}

            def _fake_run_round(**kwargs):
                call_counter["n"] += 1
                rid = call_counter["n"]
                # Round 1 and Round 2 fail (round 1 is evicted after round 50); rounds 3..55 pass.
                ok = rid > 2
                return {
                    "round_id": rid,
                    "timestamp_utc": "2026-12-21T00:00:00Z",
                    "entries": [
                        {
                            "prompt": "p",
                            "assistant": "ok" if ok else "",
                            "nonempty": ok,
                            "runtime": {
                                "route": "chat",
                                "assist": {
                                    "enabled": True,
                                    "ok": True,
                                    "reason": "ok",
                                    "tokens": 5,
                                    "truncated": False,
                                },
                            },
                        }
                    ],
                    "prompt_count": 1,
                    "nonempty_count": 1 if ok else 0,
                    "success": ok,
                    "acceptance": {"success": ok},
                    "failure_analysis": {},
                }

            argv = [
                "agi_self_evolution_daemon.py",
                "--rounds",
                "55",
                "--max-rounds-memory",
                "50",
                "--max-alerts-memory",
                "1",
                "--interval-minutes",
                "0.0",
                "--skip-trust-check",
                "--assist-provider",
                "none",
                "--fail-on-empty",
                "--no-auto-start-server",
            ]
            with mock.patch.object(daemon, "ROOT", root), mock.patch.object(
                daemon, "_wait_server_ready", return_value=True
            ), mock.patch.object(
                daemon, "run_round", side_effect=_fake_run_round
            ), mock.patch.object(
                daemon.time, "sleep", return_value=None
            ), mock.patch.object(
                sys, "argv", argv
            ):
                with self.assertRaises(SystemExit) as ctx:
                    daemon.main()

            self.assertIn("empty/invalid responses", str(ctx.exception))
            daily_files = sorted((root / "reports").glob("agi_self_evolution_daily_*.json"))
            self.assertEqual(len(daily_files), 1)
            daily = json.loads(daily_files[0].read_text(encoding="utf-8"))
            self.assertEqual(daily["meta"]["round_count"], 55)
            self.assertEqual(daily["meta"]["failed_rounds"], 2)
            self.assertEqual(daily["meta"]["retained_rounds_in_memory"], 50)
            self.assertEqual(daily["meta"]["retained_alerts_in_memory"], 1)
            self.assertEqual(daily["meta"]["dropped_alerts"], 1)

    def test_main_interrupt_writes_daily_report_and_no_double_goal_synth(self):
        daemon = _load_daemon_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = {"synth": 0, "rounds": 0}

            def _fake_synth(**kwargs):
                calls["synth"] += 1
                return ["goal one executable task"]

            def _fake_round(**kwargs):
                calls["rounds"] += 1
                if calls["rounds"] == 2:
                    raise KeyboardInterrupt()
                return {
                    "round_id": 1,
                    "timestamp_utc": "2026-12-21T00:00:00Z",
                    "entries": [],
                    "prompt_count": 0,
                    "nonempty_count": 0,
                    "success": True,
                    "acceptance": {"success": True},
                    "failure_analysis": {},
                }

            argv = [
                "agi_self_evolution_daemon.py",
                "--rounds",
                "5",
                "--interval-minutes",
                "0.0",
                "--memory-warn-mb",
                "-10",
                "--memory-critical-mb",
                "0.5",
                "--skip-trust-check",
                "--assist-provider",
                "none",
                "--no-auto-start-server",
            ]
            with mock.patch.object(daemon, "ROOT", root), mock.patch.object(
                daemon, "_wait_server_ready", return_value=True
            ), mock.patch.object(
                daemon, "_synthesize_external_goals", side_effect=_fake_synth
            ), mock.patch.object(
                daemon, "run_round", side_effect=_fake_round
            ), mock.patch.object(
                daemon.time, "sleep", return_value=None
            ), mock.patch.object(
                sys, "argv", argv
            ):
                with self.assertRaises(KeyboardInterrupt):
                    daemon.main()

            self.assertEqual(calls["synth"], 1)
            daily_files = sorted((root / "reports").glob("agi_self_evolution_daily_*.json"))
            self.assertEqual(len(daily_files), 1)
            daily = json.loads(daily_files[0].read_text(encoding="utf-8"))
            self.assertEqual(daily["meta"]["round_count"], 1)


if __name__ == "__main__":
    unittest.main()
