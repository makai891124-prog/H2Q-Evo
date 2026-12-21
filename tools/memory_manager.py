#!/usr/bin/env python3
"""Memory management utilities for long-running AGI evolution processes.

Prevents buffer overflow and memory leaks in continuous CLI runs.
"""

import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that `value` is a strict positive integer (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_positive_float(value: Any, name: str) -> float:
    """Validate that `value` is a finite positive number (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return result


def safe_env_int(
    name: str,
    default: int,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Parse an integer environment variable, warning and falling back on bad values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        logger.warning("Invalid integer env var %s=%r; using default %s", name, raw, default)
        return default
    if min_value is not None and value < min_value:
        logger.warning(
            "Env var %s=%s is below minimum %s; using default %s",
            name,
            value,
            min_value,
            default,
        )
        return default
    if max_value is not None and value > max_value:
        logger.warning(
            "Env var %s=%s exceeds maximum %s; using default %s",
            name,
            value,
            max_value,
            default,
        )
        return default
    return value


def safe_env_float(
    name: str,
    default: float,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    """Parse a finite float environment variable, warning and falling back on bad values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        logger.warning("Invalid float env var %s=%r; using default %s", name, raw, default)
        return default
    if not math.isfinite(value):
        logger.warning("Non-finite float env var %s=%r; using default %s", name, raw, default)
        return default
    if min_value is not None and value < min_value:
        logger.warning(
            "Env var %s=%s is below minimum %s; using default %s",
            name,
            value,
            min_value,
            default,
        )
        return default
    if max_value is not None and value > max_value:
        logger.warning(
            "Env var %s=%s exceeds maximum %s; using default %s",
            name,
            value,
            max_value,
            default,
        )
        return default
    return value


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    """Write JSON atomically to `target_path` via a sibling temp file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
            tmp_file.flush()
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


class SlidingWindowBuffer:
    """Maintains a bounded in-memory buffer with automatic archival to disk."""

    def __init__(self, max_size: int = 100, archive_dir: Optional[Path] = None):
        """
        Args:
            max_size: Maximum number of items to keep in memory (must be >= 1).
            archive_dir: Directory for archived items. If None, evicted items are dropped.
        """
        self.max_size = _validate_positive_int(max_size, "max_size")
        self.archive_dir = Path(archive_dir) if archive_dir is not None else None
        if self.archive_dir is not None:
            self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.buffer: Deque[Dict[str, Any]] = deque(maxlen=self.max_size)
        self.evicted_count = 0
        self.archive_count = 0
        self.dropped_count = 0
        self._archive_seq = self._scan_next_archive_seq()
        self._lock = threading.Lock()

    def _scan_next_archive_seq(self) -> int:
        if self.archive_dir is None or not self.archive_dir.exists():
            return 0
        max_idx = -1
        for path in self.archive_dir.glob("archived_item_*.json"):
            suffix = path.stem[len("archived_item_") :]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))
        return max_idx + 1

    @property
    def archived_count(self) -> int:
        return self.archive_count

    def append(self, item: Dict[str, Any]) -> None:
        """Add item to buffer; older items are archived or dropped."""
        with self._lock:
            if len(self.buffer) >= self.max_size:
                self.evicted_count += 1
                if self.archive_dir is not None:
                    try:
                        oldest = dict(self.buffer[0]) if isinstance(self.buffer[0], dict) else self.buffer[0]
                        while (self.archive_dir / f"archived_item_{self._archive_seq:06d}.json").exists():
                            self._archive_seq += 1
                        self._archive_item(oldest, self._archive_seq)
                        self._archive_seq += 1
                        self.archive_count += 1
                    except Exception as e:
                        logger.warning("Failed to archive item: %s", e)
                        self.dropped_count += 1
                else:
                    self.dropped_count += 1

            self.buffer.append(item)

    def _archive_item(self, item: Dict[str, Any], idx: int) -> None:
        """Write item atomically to disk archive, raising on failure."""
        if self.archive_dir is None:
            raise RuntimeError("archive_dir is not configured")
        archive_file = self.archive_dir / f"archived_item_{idx:06d}.json"
        try:
            _atomic_write_json(archive_file, item)
        except Exception as e:
            logger.error("Failed to write archive file %s: %s", archive_file, e)
            raise

    def get_all(self) -> List[Dict[str, Any]]:
        """Return current buffer contents."""
        with self._lock:
            return list(self.buffer)

    def get_stats(self) -> Dict[str, Any]:
        """Return buffer statistics."""
        with self._lock:
            return {
                "current_size": len(self.buffer),
                "max_size": self.max_size,
                "evicted_count": self.evicted_count,
                "archived_count": self.archive_count,
                "dropped_count": self.dropped_count,
            }


class MetricsRotator:
    """Rotates historical metrics to prevent unbounded growth."""

    def __init__(
        self,
        max_records: int = 1000,
        checkpoint_size: int = 200,
        checkpoint_dir: Optional[Path] = None,
    ):
        """
        Args:
            max_records: Maximum metrics records to keep in memory (must be >= 1).
            checkpoint_size: Write to disk after this many new records (must be >= 1).
            checkpoint_dir: Directory for checkpoint files (created lazily on write).
        """
        self.max_records = _validate_positive_int(max_records, "max_records")
        validated_checkpoint = _validate_positive_int(checkpoint_size, "checkpoint_size")
        self.checkpoint_size = min(self.max_records, validated_checkpoint)
        self.records: Deque[Dict[str, Any]] = deque(maxlen=self.max_records)
        self.checkpoint_idx = 0
        self._checkpoint_seq = 0
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else Path(".")
        self.new_since_checkpoint = 0
        self._lock = threading.Lock()

    def append(self, record: Dict[str, Any]) -> Optional[Path]:
        """Add record; returns checkpoint file if checkpoint was written."""
        with self._lock:
            self.records.append(record)
            self.new_since_checkpoint += 1
            checkpoint_file: Optional[Path] = None

            if self.new_since_checkpoint >= self.checkpoint_size:
                checkpoint_file = self._write_checkpoint_locked()
                if checkpoint_file is not None:
                    self.checkpoint_idx += self.new_since_checkpoint
                    self.new_since_checkpoint = 0

            return checkpoint_file

    def checkpoint_records(
        self,
        records: List[Dict[str, Any]],
        prefix: str = "metrics_checkpoint",
    ) -> Optional[Path]:
        """Atomically persist an arbitrary list of records with a unique monotonic filename."""
        with self._lock:
            return self._write_records_locked(records, prefix=prefix)

    def _write_records_locked(
        self,
        checkpoint_records: List[Dict[str, Any]],
        prefix: str = "metrics_checkpoint",
    ) -> Optional[Path]:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._checkpoint_seq += 1
        checkpoint_file = self.checkpoint_dir / f"{prefix}_{ts}_{self._checkpoint_seq:06d}.json"
        while checkpoint_file.exists():
            self._checkpoint_seq += 1
            checkpoint_file = self.checkpoint_dir / f"{prefix}_{ts}_{self._checkpoint_seq:06d}.json"
        try:
            _atomic_write_json(checkpoint_file, checkpoint_records)
            logger.info("Metrics checkpoint written: %s", checkpoint_file)
            return checkpoint_file
        except Exception as e:
            logger.error("Failed to write checkpoint %s: %s", checkpoint_file, e)
            return None

    def _write_checkpoint_locked(self) -> Optional[Path]:
        count = min(self.new_since_checkpoint, len(self.records))
        checkpoint_records = list(self.records)[-count:] if count > 0 else []
        return self._write_records_locked(checkpoint_records, prefix="metrics_checkpoint")

    def _write_checkpoint(self) -> Optional[Path]:
        """Write checkpoint file with metrics since last checkpoint."""
        with self._lock:
            return self._write_checkpoint_locked()

    def load_existing(self, records: List[Dict[str, Any]]) -> None:
        """Load existing records without creating checkpoint side effects."""
        with self._lock:
            self.records = deque(records[-self.max_records:], maxlen=self.max_records)
            self.checkpoint_idx = len(self.records)
            self.new_since_checkpoint = 0

    def get_records(self) -> List[Dict[str, Any]]:
        """Return current records."""
        with self._lock:
            return list(self.records)

    def get_tail_records(self, limit: int) -> List[Dict[str, Any]]:
        """Return the most recent N records."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        n = max(0, limit)
        if n == 0:
            return []
        with self._lock:
            return list(self.records)[-n:]

    def get_stats(self) -> Dict[str, Any]:
        """Return rotator statistics."""
        with self._lock:
            return {
                "current_count": len(self.records),
                "max_records": self.max_records,
                "checkpoint_idx": self.checkpoint_idx,
                "checkpoint_seq": self._checkpoint_seq,
                "new_since_checkpoint": self.new_since_checkpoint,
            }


class StreamingJSONWriter:
    """Writes large JSON structures incrementally to prevent memory buildup."""

    def __init__(self, filepath: Path, mode: str = "w"):
        """
        Args:
            filepath: Output file path.
            mode: Must be "w" (append mode cannot produce valid JSON objects).
        """
        if mode != "w":
            raise ValueError(f"StreamingJSONWriter only supports mode='w', got {mode!r}")
        self.filepath = Path(filepath)
        self.mode = mode
        self.file = None
        self.first_item = True
        self._failed = False

    def __enter__(self):
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.filepath, self.mode, encoding="utf-8")
        try:
            self.file.write("{\n")
        except Exception:
            self._failed = True
            self.file.close()
            self.file = None
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            try:
                if exc_type is None and not self._failed:
                    self.file.write("\n}\n")
                    self.file.flush()
            finally:
                self.file.close()
                self.file = None
        return False

    def _ensure_ready(self) -> None:
        if not self.file:
            raise RuntimeError("StreamingJSONWriter not used as context manager")
        if self._failed:
            raise RuntimeError("StreamingJSONWriter cannot write after a previous failure")

    def write_key_value(self, key: str, value: Any) -> None:
        """Write a top-level key-value pair."""
        self._ensure_ready()
        encoded_key = json.dumps(str(key), ensure_ascii=False)
        try:
            if not self.first_item:
                self.file.write(",\n")
            self.first_item = False
            self.file.write(f"  {encoded_key}: ")
            json.dump(value, self.file, ensure_ascii=False, separators=(",", ":"))
            self.file.flush()
        except Exception:
            self._failed = True
            raise

    def write_iterable_array(self, key: str, values: Iterable[Any]) -> None:
        """Write a top-level key whose value is an array streamed item-by-item."""
        self._ensure_ready()
        encoded_key = json.dumps(str(key), ensure_ascii=False)
        try:
            if not self.first_item:
                self.file.write(",\n")
            self.first_item = False
            self.file.write(f"  {encoded_key}: [")
            first = True
            for idx, item in enumerate(values, start=1):
                if not first:
                    self.file.write(",")
                first = False
                json.dump(item, self.file, ensure_ascii=False, separators=(",", ":"))
                if idx % 100 == 0:
                    self.file.flush()
            self.file.write("]")
            self.file.flush()
        except Exception:
            self._failed = True
            raise


class LogBufferFlusher:
    """Periodically flushes logger handlers to prevent log buffer buildup."""

    def __init__(self, flush_interval: float = 10.0):
        """
        Args:
            flush_interval: Flush every N seconds (must be > 0).
        """
        self.flush_interval = _validate_positive_float(flush_interval, "flush_interval")
        self.last_flush = time.monotonic()
        self._lock = threading.Lock()

    def maybe_flush(self) -> bool:
        """Flush if interval exceeded; returns True if flushed."""
        with self._lock:
            now = time.monotonic()
            if now - self.last_flush >= self.flush_interval:
                self.flush()
                self.last_flush = now
                return True
            return False

    @staticmethod
    def flush() -> None:
        """Flush all logger handlers without re-entering logging on failure."""
        for handler in list(logging.root.handlers):
            if hasattr(handler, "flush"):
                try:
                    handler.flush()
                except Exception as e:
                    try:
                        if sys.stderr is not None:
                            sys.stderr.write(f"Failed to flush handler {handler}: {e}\n")
                    except Exception:
                        pass


class MemoryWatchdog:
    """Monitors process memory usage and alerts on threshold breach."""

    def __init__(
        self,
        warn_mb: float = 500.0,
        critical_mb: float = 1000.0,
        check_interval: float = 30.0,
    ):
        """
        Args:
            warn_mb: Warn if memory exceeds this (MB, must be > 0).
            critical_mb: Critical alert if memory exceeds this (MB, must be >= warn_mb).
            check_interval: Minimum seconds between checks (must be > 0).
        """
        self.warn_mb = _validate_positive_float(warn_mb, "warn_mb")
        self.critical_mb = _validate_positive_float(critical_mb, "critical_mb")
        if self.critical_mb < self.warn_mb:
            raise ValueError(
                f"critical_mb ({self.critical_mb}) must be >= warn_mb ({self.warn_mb})"
            )
        self.check_interval = _validate_positive_float(check_interval, "check_interval")
        self.last_check = time.monotonic()
        self._lock = threading.Lock()

    def check_and_warn(self) -> Dict[str, Any]:
        """Check memory usage; return status."""
        with self._lock:
            now = time.monotonic()
            if now - self.last_check < self.check_interval:
                return {"checked": False}

        try:
            import psutil

            proc = psutil.Process(os.getpid())
            mem_mb = proc.memory_info().rss / 1024 / 1024
        except ImportError:
            logger.debug("psutil not available; memory watchdog disabled")
            return {"checked": False, "reason": "psutil-not-available"}
        except Exception as e:
            logger.warning("Memory check failed: %s", e)
            return {"checked": False, "reason": str(e)}

        with self._lock:
            self.last_check = now

        status = "ok"
        if mem_mb >= self.critical_mb:
            status = "critical"
            logger.error(
                "CRITICAL: Memory usage %.1f MB exceeds %s MB",
                mem_mb,
                self.critical_mb,
            )
        elif mem_mb >= self.warn_mb:
            status = "warn"
            logger.warning(
                "Memory usage %.1f MB exceeds warn threshold %s MB",
                mem_mb,
                self.warn_mb,
            )
        return {
            "checked": True,
            "memory_mb": mem_mb,
            "status": status,
        }


def enable_unbuffered_logging() -> None:
    """Configure Python and logging for line-buffered/flushed output without replacing streams."""
    os.environ["PYTHONUNBUFFERED"] = "1"

    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception as e:
                logger.debug("Failed to reconfigure stream %r: %s", stream, e)

    for handler in list(logging.root.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            stream = getattr(handler, "stream", None)
            if stream is not None and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(line_buffering=True)
                except Exception as e:
                    logger.debug("Failed to reconfigure handler stream %r: %s", handler, e)
        if hasattr(handler, "flush"):
            try:
                handler.flush()
            except Exception as e:
                logger.debug("Failed to flush handler: %s", e)
