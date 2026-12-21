"""
topo_bridge.py — Python ctypes bridge for the C Topological Pointer-Reuse Engine.

Provides a clean Python API over the C shared library, enabling
benchmark orchestration and integration with the H2Q-Evo framework.
"""

from __future__ import annotations

import ctypes
import platform
import subprocess
from ctypes import (
    Structure,
    c_double,
    c_int,
    c_uint16,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path
from typing import Optional

TOPO_MAX_EDGES = 64
TOPO_MAX_PRECISION = 31
MAX_NUM_NODES = 1_000_000
MAX_STEPS = 65535
MAX_SEED = 0xFFFFFFFF


def _require_int_in_range(name: str, value: object, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (got {type(value).__name__})")
    if not (lo <= value <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}] (got {value})")
    return value


# ─── C structure mirrors ───

class BenchmarkResult(Structure):
    _fields_ = [
        ("num_nodes",             c_uint64),
        ("num_edges",             c_uint64),
        ("build_time_us",         c_double),
        ("propagate_time_us",     c_double),
        ("morphism_count",        c_uint64),
        ("truncation_events",     c_uint64),
        ("collision_events",      c_uint64),
        ("queue_overflow_events", c_uint64),
        ("max_step",              c_uint32),
        ("memory_bytes",          c_double),
        ("ops_per_second",        c_double),
        ("nodes_visited",         c_uint64),
    ]

    def to_dict(self) -> dict:
        return {f[0]: getattr(self, f[0]) for f in self._fields_}


class PropagationStats(Structure):
    _fields_ = [
        ("morphism_count",        c_uint64),
        ("nodes_visited",         c_uint64),
        ("truncation_events",     c_uint64),
        ("collision_events",      c_uint64),
        ("queue_overflow_events", c_uint64),
        ("max_step_reached",      c_uint32),
        ("max_precision_seen",    c_uint32),
        ("elapsed_us",            c_double),
    ]

    def to_dict(self) -> dict:
        return {f[0]: getattr(self, f[0]) for f in self._fields_}


# ─── Library loader ───

_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None
_LIB_DIR = Path(__file__).resolve().parent


def _build_library() -> Path:
    """Build the shared library on Linux if it does not exist."""
    so_path = _LIB_DIR / "libtopo_engine.so"
    if so_path.exists():
        return so_path

    if platform.system() != "Linux":
        raise RuntimeError(
            f"Shared library {so_path} is unavailable on {platform.system()}. "
            "Automatic build via make/gcc is only supported on Linux (or WSL Ubuntu); "
            "build libtopo_engine.so on Linux/WSL or pass lib_path explicitly."
        )

    print("[topo_bridge] Building libtopo_engine.so ...")
    try:
        result = subprocess.run(
            ["make", "-C", str(_LIB_DIR), "all"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Building topo_engine timed out after 60s") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Cannot build libtopo_engine.so: 'make' (or gcc) not found on PATH"
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to build topo_engine:\n{result.stderr}\n{result.stdout}"
        )
    if not so_path.exists():
        raise FileNotFoundError(f"Build succeeded but {so_path} not found")

    print(f"[topo_bridge] Built {so_path}")
    return so_path


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.topo_run_benchmark.argtypes = [c_uint64, c_uint16, c_int, c_uint32]
    lib.topo_run_benchmark.restype  = BenchmarkResult

    lib.calculate_taylor_decay.argtypes = [c_int, c_int]
    lib.calculate_taylor_decay.restype  = c_double

    lib.topo_node_create.argtypes = [c_uint64, c_uint32]
    lib.topo_node_create.restype  = c_void_p

    lib.topo_node_destroy.argtypes = [c_void_p]
    lib.topo_node_destroy.restype  = None

    lib.topo_node_add_edge.argtypes = [c_void_p, c_void_p]
    lib.topo_node_add_edge.restype  = c_int

    lib.topo_node_collides.argtypes = [c_void_p, c_void_p]
    lib.topo_node_collides.restype  = c_int

    lib.expand_leftward_precision.argtypes = [c_void_p]
    lib.expand_leftward_precision.restype  = c_void_p

    lib.propagate_from_origin.argtypes = [c_void_p, c_int, c_void_p]
    lib.propagate_from_origin.restype  = None


def get_lib(lib_path: Optional[str | Path] = None) -> ctypes.CDLL:
    """Load (and build on Linux if needed) the C shared library."""
    global _LIB, _LIB_PATH
    if lib_path is not None:
        resolved = Path(lib_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Specified libtopo_engine library not found: {resolved}")
        if _LIB is None or _LIB_PATH != resolved:
            loaded = ctypes.CDLL(str(resolved))
            _bind_signatures(loaded)
            _LIB = loaded
            _LIB_PATH = resolved
        return _LIB

    if _LIB is not None:
        return _LIB

    so_path = _build_library()
    loaded = ctypes.CDLL(str(so_path))
    _bind_signatures(loaded)
    _LIB = loaded
    _LIB_PATH = so_path.resolve()
    return _LIB


# ─── High-level Python API ───

def run_benchmark(num_nodes: int, avg_edges: int = 4,
                  max_steps: int = 10, seed: int = 42) -> dict:
    """
    Run a build + single-origin bounded BFS + measure cycle in the C engine.

    Note: propagation starts from node 0 up to `max_steps` hops (NOT full-graph
    all-pairs attention).
    """
    _require_int_in_range("num_nodes", num_nodes, 1, MAX_NUM_NODES)
    _require_int_in_range("avg_edges", avg_edges, 0, TOPO_MAX_EDGES)
    _require_int_in_range("max_steps", max_steps, 0, MAX_STEPS)
    _require_int_in_range("seed", seed, 0, MAX_SEED)

    lib = get_lib()
    result = lib.topo_run_benchmark(
        c_uint64(num_nodes),
        c_uint16(avg_edges),
        c_int(max_steps),
        c_uint32(seed),
    )
    return result.to_dict()


def taylor_decay(step: int, precision: int) -> float:
    """Compute Taylor decay value for a given step and precision."""
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError(f"step must be an int (got {type(step).__name__})")
    if isinstance(precision, bool) or not isinstance(precision, int):
        raise TypeError(f"precision must be an int (got {type(precision).__name__})")
    lib = get_lib()
    return float(lib.calculate_taylor_decay(c_int(step), c_int(precision)))


def run_scaling_benchmark(sizes: list[int], avg_edges: int = 4,
                          max_steps: int = 10, seed: int = 42) -> list[dict]:
    """Run benchmarks at multiple network sizes for scaling analysis."""
    results = []
    for n in sizes:
        r = run_benchmark(n, avg_edges, max_steps, seed)
        results.append(r)
    return results
