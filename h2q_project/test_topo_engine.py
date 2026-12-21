"""
test_topo_engine.py — Unit tests for the Topological Pointer-Reuse Engine.

Scope note: `topo_run_benchmark` performs single-origin bounded BFS from node 0
up to `max_steps` hops (NOT full-graph all-pairs attention).
"""
import ctypes
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "topo_engine"))
from topo_bridge import TOPO_MAX_PRECISION, get_lib, run_benchmark, taylor_decay  # noqa: E402


class TestTaylorDecay:
    """Verify Taylor decay = 1/s! is computed correctly."""

    @pytest.mark.parametrize("step", range(21))
    def test_decay_matches_factorial(self, step):
        computed = taylor_decay(step, 4)
        expected = 1.0 / math.factorial(step)
        assert abs(computed - expected) < 1e-12

    def test_high_step_returns_zero(self):
        assert taylor_decay(21, 4) == 0.0


class TestTruncationThreshold:
    """Truncation should fire at progressively later steps for higher precision."""

    def test_higher_precision_delays_cutoff(self):
        cutoffs = []
        for precision in [2, 4, 6, 8]:
            threshold = 1.0 / (2 ** precision)
            expected = next(
                s for s in range(21) if (1.0 / math.factorial(s)) < threshold
            )
            computed = next(
                s for s in range(21) if taylor_decay(s, precision) < threshold
            )
            assert computed == expected
            cutoffs.append(computed)
        assert cutoffs == sorted(cutoffs)
        assert len(cutoffs) == 4


class TestSmallNetwork:
    """Basic invariants on a small network."""

    def test_propagation_invariants(self):
        r = run_benchmark(num_nodes=100, avg_edges=3, max_steps=8, seed=1)
        assert r["num_nodes"] == 100
        assert r["num_edges"] > 0
        assert r["morphism_count"] > 0
        assert r["nodes_visited"] >= 2
        assert r["nodes_visited"] <= r["morphism_count"] + 1
        assert r["queue_overflow_events"] == 0
        assert r["max_step"] <= 8

    def test_avg_edges_zero_is_safe(self):
        r = run_benchmark(num_nodes=32, avg_edges=0, max_steps=5, seed=7)
        assert r["num_nodes"] == 32
        assert r["num_edges"] == 0
        assert r["morphism_count"] == 0
        assert r["truncation_events"] == 0
        assert r["nodes_visited"] == 1
        assert r["queue_overflow_events"] == 0


class TestSafetyAndValidation:
    """Verify bounds checks, precision limits, and leftward expansion."""

    def test_precision_32_rejected(self):
        lib = get_lib()
        node = lib.topo_node_create(42, 32)
        assert node is None

    def test_expand_leftward_precision_bounds(self):
        lib = get_lib()
        at_max = lib.topo_node_create(42, TOPO_MAX_PRECISION)
        assert at_max is not None
        try:
            assert lib.expand_leftward_precision(at_max) is None
        finally:
            lib.topo_node_destroy(at_max)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_nodes": True, "avg_edges": 4, "max_steps": 5, "seed": 1},
            {"num_nodes": 0, "avg_edges": 4, "max_steps": 5, "seed": 1},
            {"num_nodes": 1_000_001, "avg_edges": 4, "max_steps": 5, "seed": 1},
            {"num_nodes": 10, "avg_edges": -1, "max_steps": 5, "seed": 1},
            {"num_nodes": 10, "avg_edges": 65, "max_steps": 5, "seed": 1},
            {"num_nodes": 10, "avg_edges": 4, "max_steps": -1, "seed": 1},
            {"num_nodes": 10, "avg_edges": 4, "max_steps": 65536, "seed": 1},
            {"num_nodes": 10, "avg_edges": 4, "max_steps": 5, "seed": False},
        ],
    )
    def test_invalid_inputs_rejected(self, kwargs):
        with pytest.raises((TypeError, ValueError)):
            run_benchmark(**kwargs)


class TestScaling:
    """Single-origin bounded BFS morphism count must be sub-quadratic in N."""

    @pytest.mark.parametrize("n", [500, 1000, 5000, 10000])
    def test_sub_quadratic(self, n):
        r = run_benchmark(n, avg_edges=4, max_steps=10, seed=42)
        ratio = r["morphism_count"] / (n * n)
        assert ratio < 0.1, f"ratio={ratio:.6f} is not sub-quadratic"
        assert r["queue_overflow_events"] == 0


class TestMemoryEfficiency:
    """Topology memory should be ≪ dense N×N float32 matrix."""

    def test_memory_much_smaller_than_dense(self):
        n = 10000
        r = run_benchmark(n, avg_edges=4, max_steps=10, seed=42)
        dense_bytes = n * n * 4  # float32
        assert r["memory_bytes"] < dense_bytes * 0.01


class TestCollisionDetection:
    """Collisions should be detected during propagation and drop with precision."""

    def test_collisions_detected(self):
        r = run_benchmark(1000, avg_edges=4, max_steps=8, seed=6)
        assert r["collision_events"] > 0

    def test_collisions_decrease_with_precision(self):
        from topo_bridge import PropagationStats

        lib = get_lib()
        n = 256
        rates = []
        for prec in (2, 4, 6, 8):
            nodes = [lib.topo_node_create(i, prec) for i in range(n)]
            assert all(ptr is not None for ptr in nodes)
            try:
                for i in range(n):
                    for off in (1, 4, 16, 64):
                        lib.topo_node_add_edge(nodes[i], nodes[(i + off) % n])
                stats = PropagationStats()
                lib.propagate_from_origin(nodes[0], 10, ctypes.byref(stats))
                rates.append(stats.collision_events / max(stats.morphism_count, 1))
            finally:
                for ptr in nodes:
                    lib.topo_node_destroy(ptr)
        assert rates[0] > rates[1] > rates[2] > rates[3] == 0.0


class TestThroughput:
    """Engine should sustain high morphism ops/sec with zero overflows."""

    def test_high_throughput(self):
        r = run_benchmark(10000, avg_edges=4, max_steps=10, seed=42)
        assert r["ops_per_second"] > 500_000
        assert r["queue_overflow_events"] == 0
