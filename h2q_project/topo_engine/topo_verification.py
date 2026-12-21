#!/usr/bin/env python3
"""
topo_verification.py — Verification & performance analysis of the
Topological Pointer-Reuse Network Engine.

IMPORTANT SCOPE NOTE:
  `propagate_from_origin` runs a SINGLE-ORIGIN bounded BFS (starting at node 0
  with `max_steps=10`, pruned by Taylor decay 1/s! < 1/2^precision).
  It is NOT full-graph all-pairs attention. Any comparison against a dense
  N×N matrix-vector multiply compares bounded local routing against a global
  O(N²) linear operator and must be interpreted strictly within that scope.

Run:
    PYTHONPATH=. python3 h2q_project/topo_engine/topo_verification.py
    PYTHONPATH=. python3 h2q_project/topo_engine/topo_verification.py --lib /tmp/libtopo_engine.so
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import statistics
import sys
import time
from pathlib import Path

# Ensure the topo_engine package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from topo_bridge import (  # noqa: E402
    TOPO_MAX_PRECISION,
    PropagationStats,
    get_lib,
    run_benchmark,
    taylor_decay,
)

DENSE_COMPARISON_SEED = 1234


class _TopoNodeMirror(ctypes.Structure):
    _fields_ = [
        ("base_id",                ctypes.c_uint64),
        ("p_adic_precision",       ctypes.c_uint32),
        ("congruence_class",       ctypes.c_uint32),
        ("directed_edges",         ctypes.c_void_p),
        ("num_edges",              ctypes.c_uint16),
        ("edge_capacity",          ctypes.c_uint16),
        ("relative_step_distance", ctypes.c_uint16),
        ("visited",                ctypes.c_uint8),
        ("_pad",                   ctypes.c_uint8),
    ]


# ═══════════════════════════════════════════════════════════════════════
# 1. UNIT-LEVEL CORRECTNESS TESTS
# ═══════════════════════════════════════════════════════════════════════

def test_taylor_decay() -> bool:
    """Verify Taylor decay = 1/s! matches expectations."""
    print("=" * 70)
    print("TEST 1: Taylor Decay Correctness")
    print("=" * 70)

    errors = 0
    for step in range(21):
        computed = taylor_decay(step, 4)
        expected = 1.0 / math.factorial(step)
        rel_err = abs(computed - expected) / max(expected, 1e-30)
        status = "OK" if rel_err < 1e-10 else "FAIL"
        if status == "FAIL":
            errors += 1
        if step < 13 or status == "FAIL":
            print(f"  step={step:2d}  decay={computed:.12e}  expected={expected:.12e}"
                  f"  rel_err={rel_err:.2e}  [{status}]")

    if taylor_decay(21, 4) != 0.0:
        errors += 1
        print("  step=21  expected 0.0  [FAIL]")

    ok = errors == 0
    print(f"\n  Result: {'PASS' if ok else 'FAIL'} ({errors} errors)\n")
    return ok


def test_truncation_threshold() -> bool:
    """Verify that truncation fires at the exact step where 1/s! < 1/2^precision."""
    print("=" * 70)
    print("TEST 2: Truncation Threshold Logic")
    print("=" * 70)

    ok = True
    cutoffs: list[int] = []
    for precision in [2, 4, 6, 8]:
        threshold = 1.0 / (2 ** precision)
        cutoff_step = None
        expected_cutoff = None
        for step in range(21):
            d = taylor_decay(step, precision)
            if d < threshold and cutoff_step is None:
                cutoff_step = step
            if (1.0 / math.factorial(step)) < threshold and expected_cutoff is None:
                expected_cutoff = step

        match = cutoff_step is not None and cutoff_step == expected_cutoff
        ok &= match
        if cutoff_step is not None:
            cutoffs.append(cutoff_step)
        print(f"  precision={precision}  threshold={threshold:.6f}"
              f"  cutoff_at_step={cutoff_step}  expected={expected_cutoff}"
              f"  [{'OK' if match else 'FAIL'}]")

    monotonic = len(cutoffs) == 4 and cutoffs == sorted(cutoffs)
    ok &= monotonic
    print(f"  Monotonic non-decreasing cutoffs: {monotonic}")
    print(f"\n  Result: {'PASS' if ok else 'FAIL'}\n")
    return ok


def test_small_network() -> bool:
    """Run a tiny network and verify basic invariants."""
    print("=" * 70)
    print("TEST 3: Small Network Propagation (single-origin BFS)")
    print("=" * 70)

    r = run_benchmark(num_nodes=100, avg_edges=3, max_steps=8, seed=1)
    print(f"  Nodes:              {r['num_nodes']}")
    print(f"  Edges:              {r['num_edges']}")
    print(f"  Nodes visited:      {r['nodes_visited']}")
    print(f"  Morphisms (jumps):  {r['morphism_count']}")
    print(f"  Truncation events:  {r['truncation_events']}")
    print(f"  Collision events:   {r['collision_events']}")
    print(f"  Queue overflows:    {r['queue_overflow_events']}")
    print(f"  Max step reached:   {r['max_step']}")
    print(f"  Build time:         {r['build_time_us']:.1f} µs")
    print(f"  Propagate time:     {r['propagate_time_us']:.1f} µs")

    ok = (
        r["num_nodes"] == 100
        and r["num_edges"] > 0
        and r["morphism_count"] > 0
        and r["nodes_visited"] >= 2
        and r["nodes_visited"] <= r["morphism_count"] + 1
        and r["queue_overflow_events"] == 0
        and r["max_step"] <= 8
    )
    print(f"\n  Result: {'PASS' if ok else 'FAIL'}\n")
    return ok


def test_safety_and_edge_cases() -> bool:
    """Test precision=32 rejection, avg_edges=0, and expand_leftward_precision."""
    print("=" * 70)
    print("TEST 3b: Safety Bounds & Edge Cases")
    print("=" * 70)

    lib = get_lib()
    ok = True

    # 1. precision=32 (and > TOPO_MAX_PRECISION) must be rejected (NULL)
    p32 = lib.topo_node_create(42, 32)
    p32_ok = p32 is None
    if p32 is not None:
        lib.topo_node_destroy(p32)
    ok &= p32_ok
    print(f"  precision=32 rejected (NULL):         {p32_ok}")

    # 2. precision=TOPO_MAX_PRECISION (31) succeeds, cannot expand further
    pmax = lib.topo_node_create(42, TOPO_MAX_PRECISION)
    pmax_created = pmax is not None
    expand_at_max = lib.expand_leftward_precision(pmax) if pmax else None
    pmax_no_expand = pmax_created and expand_at_max is None
    if expand_at_max is not None:
        m = _TopoNodeMirror.from_address(expand_at_max)
        if m.directed_edges:
            child_b = ctypes.c_void_p.from_address(m.directed_edges).value
            if child_b:
                lib.topo_node_destroy(child_b)
        lib.topo_node_destroy(expand_at_max)
    if pmax is not None:
        lib.topo_node_destroy(pmax)
    ok &= pmax_no_expand
    print(f"  expand at TOPO_MAX_PRECISION=31 NULL: {pmax_no_expand}")

    # 3. avg_edges=0 must not trigger divide-by-zero SIGFPE
    r0 = run_benchmark(num_nodes=32, avg_edges=0, max_steps=5, seed=7)
    zero_edge_ok = (
        r0["num_nodes"] == 32
        and r0["num_edges"] == 0
        and r0["morphism_count"] == 0
        and r0["truncation_events"] == 0
        and r0["nodes_visited"] == 1
        and r0["queue_overflow_events"] == 0
    )
    ok &= zero_edge_ok
    print(f"  avg_edges=0 safe & edgeless:          {zero_edge_ok}")

    # 4. expand_leftward_precision links child_b as child_a->directed_edges[0]
    parent = lib.topo_node_create(5, 4)
    target = lib.topo_node_create(99, 4)
    expand_ok = False
    if parent and target and lib.topo_node_add_edge(parent, target) == 0:
        child_a = lib.expand_leftward_precision(parent)
        if child_a is not None:
            ma = _TopoNodeMirror.from_address(child_a)
            first_edge = (
                ctypes.c_void_p.from_address(ma.directed_edges).value
                if (ma.directed_edges and ma.num_edges >= 1)
                else None
            )
            if first_edge is not None:
                mb = _TopoNodeMirror.from_address(first_edge)
                expand_ok = (
                    ma.p_adic_precision == 5
                    and mb.p_adic_precision == 5
                    and ma.base_id == 5
                    and mb.base_id == 5 + (1 << 4)
                    and ma.num_edges == 2
                    and mb.num_edges == 1
                    and lib.topo_node_collides(child_a, first_edge) == 0
                )
                lib.topo_node_destroy(first_edge)
            lib.topo_node_destroy(child_a)
    if target:
        lib.topo_node_destroy(target)
    if parent:
        lib.topo_node_destroy(parent)
    ok &= expand_ok
    print(f"  expand_leftward_precision contract:   {expand_ok}")

    # 5. Input validation rejects bool / out-of-range values
    val_ok = True
    for bad_call in (
        lambda: run_benchmark(True, 4, 5, 1),      # type: ignore[arg-type]
        lambda: run_benchmark(0, 4, 5, 1),
        lambda: run_benchmark(10, 65, 5, 1),
        lambda: run_benchmark(10, -1, 5, 1),
        lambda: run_benchmark(10, 4, 65536, 1),
        lambda: run_benchmark(10, 4, -1, 1),
    ):
        try:
            bad_call()
            val_ok = False
        except (TypeError, ValueError):
            pass
    ok &= val_ok
    print(f"  topo_bridge input validation:         {val_ok}")

    print(f"\n  Result: {'PASS' if ok else 'FAIL'}\n")
    return ok


# ═══════════════════════════════════════════════════════════════════════
# 2. SCALING ANALYSIS: MORPHISM COUNT vs N² BASELINE
# ═══════════════════════════════════════════════════════════════════════

def test_scaling_analysis():
    """Compare single-origin bounded BFS morphism count against N²."""
    print("=" * 70)
    print("TEST 4: Scaling Analysis — Single-Origin BFS (max_steps=10) vs N²")
    print("=" * 70)

    sizes = [100, 500, 1000, 5000, 10000, 50000]
    results = []

    print(f"  {'N':>7s}  {'Edges':>8s}  {'Morphisms':>10s}  {'Visited':>8s}"
          f"  {'N²':>12s}  {'Ratio':>10s}  {'Trunc':>7s}  {'QOvfl':>7s}  {'Time(µs)':>10s}")
    print(f"  {'-'*7}  {'-'*8}  {'-'*10}  {'-'*8}  {'-'*12}  {'-'*10}  {'-'*7}  {'-'*7}  {'-'*10}")

    ok = True
    for n in sizes:
        r = run_benchmark(n, avg_edges=4, max_steps=10, seed=42)
        n_sq = n * n
        ratio = r["morphism_count"] / max(n_sq, 1)
        results.append({
            "N": n,
            "edges": r["num_edges"],
            "nodes_visited": r["nodes_visited"],
            "morphisms": r["morphism_count"],
            "N_squared": n_sq,
            "ratio": ratio,
            "truncations": r["truncation_events"],
            "queue_overflows": r["queue_overflow_events"],
            "time_us": r["propagate_time_us"],
            "memory_bytes": r["memory_bytes"],
            "ops_per_sec": r["ops_per_second"],
        })
        print(f"  {n:>7d}  {r['num_edges']:>8d}  {r['morphism_count']:>10d}"
              f"  {r['nodes_visited']:>8d}  {n_sq:>12d}  {ratio:>10.6f}"
              f"  {r['truncation_events']:>7d}  {r['queue_overflow_events']:>7d}"
              f"  {r['propagate_time_us']:>10.1f}")
        ok &= (
            r["num_nodes"] == n
            and r["morphism_count"] > 0
            and r["queue_overflow_events"] == 0
            and ratio < 0.1
        )

    print(f"\n  All bounded single-origin BFS runs had morphisms/N^2 < 0.1 & zero overflows: {ok}")
    print(f"  Result: {'PASS' if ok else 'FAIL'}\n")
    return results, ok


# ═══════════════════════════════════════════════════════════════════════
# 3. TRUNCATION EFFECTIVENESS
# ═══════════════════════════════════════════════════════════════════════

def test_truncation_effectiveness() -> bool:
    """Measure exact mutually-exclusive accepted vs truncated edge attempts."""
    print("=" * 70)
    print("TEST 5: Truncation Effectiveness (No Double-Counting)")
    print("=" * 70)

    max_steps_range = [3, 5, 8, 10, 15, 20]
    print(f"  {'MaxSteps':>8s}  {'Morphisms':>10s}  {'Truncated':>10s}"
          f"  {'PruneRatio':>10s}  {'NodesVisited':>12s}")

    ok = True
    prev_morphisms = -1
    prune_ratios: dict[int, float] = {}
    for ms in max_steps_range:
        r = run_benchmark(5000, avg_edges=4, max_steps=ms, seed=42)
        # morphism_count and truncation_events are mutually exclusive in C
        total_attempts = r["morphism_count"] + r["truncation_events"]
        prune_ratio = r["truncation_events"] / max(total_attempts, 1)
        prune_ratios[ms] = prune_ratio
        print(f"  {ms:>8d}  {r['morphism_count']:>10d}  {r['truncation_events']:>10d}"
              f"  {prune_ratio:>10.4f}  {r['nodes_visited']:>12d}")

        ok &= (
            total_attempts > 0
            and 0.0 <= prune_ratio <= 1.0
            and r["nodes_visited"] >= 1
            and r["nodes_visited"] <= r["morphism_count"] + 1
            and r["morphism_count"] >= prev_morphisms
            and r["queue_overflow_events"] == 0
        )
        prev_morphisms = r["morphism_count"]

    ok &= prune_ratios[10] > 0.0 and prune_ratios[20] > 0.0
    print(f"\n  Result: {'PASS' if ok else 'FAIL'}\n")
    return ok


# ═══════════════════════════════════════════════════════════════════════
# 4. MEMORY EFFICIENCY COMPARISON
# ═══════════════════════════════════════════════════════════════════════

def test_memory_efficiency() -> bool:
    """Compare total working memory (incl. edge capacity + BFSQueue) vs dense N×N float32 matrix."""
    print("=" * 70)
    print("TEST 6: Memory Efficiency — Total Engine Memory (incl. BFSQueue) vs Dense Matrix")
    print("=" * 70)

    sizes = [100, 1000, 10000, 50000]
    print(f"  {'N':>7s}  {'Topo(KB)':>10s}  {'Dense(KB)':>12s}"
          f"  {'Ratio':>8s}  {'Savings':>8s}")

    ok = True
    for n in sizes:
        r = run_benchmark(n, avg_edges=4, max_steps=10, seed=42)
        topo_kb = r["memory_bytes"] / 1024.0
        dense_kb = (n * n * 4) / 1024.0
        ratio = topo_kb / max(dense_kb, 1e-10)
        savings = (1.0 - ratio) * 100.0
        print(f"  {n:>7d}  {topo_kb:>10.1f}  {dense_kb:>12.1f}"
              f"  {ratio:>8.6f}  {savings:>7.2f}%")

        # Note: fixed 65,536-slot BFSQueue (~512 KB) exceeds dense N×N matrix at N=100;
        # require actual memory savings only once N >= 1000.
        if n < 1000:
            ok &= r["memory_bytes"] > 0
        elif n < 10000:
            ok &= r["memory_bytes"] > 0 and ratio < 0.25
        else:
            ok &= r["memory_bytes"] > 0 and ratio < 0.01

    print(f"\n  Result: {'PASS' if ok else 'FAIL'} (N=100 includes fixed ~512 KB BFSQueue)\n")
    return ok


# ═══════════════════════════════════════════════════════════════════════
# 5. COLLISION DETECTION & PRECISION SWEEP
# ═══════════════════════════════════════════════════════════════════════

def test_collision_and_precision() -> bool:
    """Sweep actual p_adic_precision on identical graph topology."""
    print("=" * 70)
    print("TEST 7: Collision Detection & True Precision Sweep")
    print("=" * 70)

    lib = get_lib()
    n = 256
    offsets = (1, 4, 16, 64)
    rates_by_prec: dict[int, float] = {}
    ok = True

    for precision in [2, 4, 6, 8]:
        nodes = [lib.topo_node_create(i, precision) for i in range(n)]
        if any(ptr is None for ptr in nodes):
            for ptr in nodes:
                if ptr is not None:
                    lib.topo_node_destroy(ptr)
            print(f"  precision={precision}  node allocation failed [FAIL]")
            return False

        for i in range(n):
            for off in offsets:
                lib.topo_node_add_edge(nodes[i], nodes[(i + off) % n])

        stats = PropagationStats()
        lib.propagate_from_origin(nodes[0], 10, ctypes.byref(stats))

        for ptr in nodes:
            lib.topo_node_destroy(ptr)

        rate = stats.collision_events / max(stats.morphism_count, 1)
        rates_by_prec[precision] = rate
        print(f"  precision={precision}  nodes={n}  visited={stats.nodes_visited}"
              f"  morphisms={stats.morphism_count}  collisions={stats.collision_events}"
              f"  collision_rate={rate:.4f}")
        ok &= stats.morphism_count > 0 and stats.queue_overflow_events == 0

    monotonic_decrease = (
        rates_by_prec[2] > rates_by_prec[4]
        and rates_by_prec[4] > rates_by_prec[6]
        and rates_by_prec[6] > rates_by_prec[8]
        and rates_by_prec[8] == 0.0
    )
    ok &= monotonic_decrease
    print(f"  Collision rate strictly decreases with precision (p=8 -> 0.0): {monotonic_decrease}")
    print(f"\n  Result: {'PASS' if ok else 'FAIL'}\n")
    return ok


# ═══════════════════════════════════════════════════════════════════════
# 6. THROUGHPUT BENCHMARK
# ═══════════════════════════════════════════════════════════════════════

def test_throughput() -> bool:
    """Measure raw single-origin BFS throughput in morphism ops/sec."""
    print("=" * 70)
    print("TEST 8: Throughput Benchmark (ops/sec, single-origin BFS)")
    print("=" * 70)

    sizes = [1000, 10000, 100000, 500000]
    min_ops_per_sec = 500_000.0
    print(f"  {'N':>8s}  {'Morphisms':>10s}  {'QOvfl':>7s}  {'Time(ms)':>10s}  {'Ops/sec':>14s}")

    ok = True
    for n in sizes:
        r = run_benchmark(n, avg_edges=4, max_steps=10, seed=42)
        time_ms = r["propagate_time_us"] / 1000.0
        print(f"  {n:>8d}  {r['morphism_count']:>10d}  {r['queue_overflow_events']:>7d}"
              f"  {time_ms:>10.3f}  {r['ops_per_second']:>14,.0f}")
        ok &= (
            r["num_nodes"] == n
            and r["morphism_count"] > 0
            and r["queue_overflow_events"] == 0
            and r["ops_per_second"] >= min_ops_per_sec
        )

    print(f"\n  All runs >= {min_ops_per_sec:,.0f} ops/sec with zero overflows: {ok}")
    print(f"  Result: {'PASS' if ok else 'FAIL'}\n")
    return ok


# ═══════════════════════════════════════════════════════════════════════
# 7. COMPARISON WITH SIMULATED DENSE O(N²) COMPUTATION
# ═══════════════════════════════════════════════════════════════════════

def test_vs_dense_simulation() -> tuple[list[dict], bool, str]:
    """
    Compare single-origin bounded BFS (node 0, max_steps=10) wall-clock time
    against a full dense N×N matrix-vector multiply (NumPy).

    Scope caveat: NOT full-graph attention — the topology engine visits only
    a bounded local neighborhood around one origin node.
    """
    print("=" * 70)
    print("TEST 9: Wall-Clock Comparison — Single-Origin BFS (max_steps=10) vs Dense MatVec")
    print("=" * 70)

    try:
        import numpy as np
    except ImportError:
        print("  numpy not available — skipping dense comparison (status: skipped)\n")
        return [], True, "skipped_numpy_unavailable"

    sizes = [100, 500, 1000, 5000, 10000]
    print(f"  {'N':>7s}  {'Topo(ms)':>10s}  {'Dense(ms)':>10s}"
          f"  {'Speedup':>8s}  {'Topo_ops':>10s}  {'Dense_ops':>10s}")

    comparison_results = []
    rng = np.random.default_rng(DENSE_COMPARISON_SEED)
    ok = True

    for n in sizes:
        r = run_benchmark(n, avg_edges=4, max_steps=10, seed=42)
        topo_ms = r["propagate_time_us"] / 1000.0

        mat = rng.standard_normal((n, n), dtype=np.float32)
        vec = rng.standard_normal(n, dtype=np.float32)
        _ = mat @ vec  # warmup
        t0 = time.perf_counter()
        _ = mat @ vec
        t1 = time.perf_counter()
        dense_ms = (t1 - t0) * 1000.0

        speedup = dense_ms / max(topo_ms, 1e-6)
        dense_ops = n * n

        row = {
            "N": n,
            "topo_ms": topo_ms,
            "dense_ms": dense_ms,
            "speedup": speedup,
            "topo_morphisms": r["morphism_count"],
            "dense_ops": dense_ops,
        }
        comparison_results.append(row)

        ok &= (
            math.isfinite(topo_ms)
            and math.isfinite(dense_ms)
            and dense_ms > 0.0
            and math.isfinite(speedup)
            and speedup > 0.0
            and r["morphism_count"] > 0
            and dense_ops == n * n
        )

        print(f"  {n:>7d}  {topo_ms:>10.3f}  {dense_ms:>10.3f}"
              f"  {speedup:>8.2f}x  {r['morphism_count']:>10d}  {dense_ops:>10d}")

    print(f"\n  Result: {'PASS' if ok else 'FAIL'} (bounded single-origin BFS vs full MatVec)\n")
    return comparison_results, ok, "measured"


def test_repeatability():
    """Quantify run-to-run stability using repeated benchmark runs."""
    print("=" * 70)
    print("TEST 10: Reliability — Repeatability Stability")
    print("=" * 70)

    repeats = 10
    cfg = {"num_nodes": 50000, "avg_edges": 4, "max_steps": 10, "seed": 42}
    runs = [run_benchmark(**cfg) for _ in range(repeats)]

    morphisms = [r["morphism_count"] for r in runs]
    ops = [r["ops_per_second"] for r in runs]
    overflows = [r["queue_overflow_events"] for r in runs]

    m_mean = statistics.mean(morphisms)
    m_std = statistics.pstdev(morphisms)
    o_mean = statistics.mean(ops)
    o_std = statistics.pstdev(ops)
    m_cv = m_std / max(m_mean, 1.0)
    o_cv = o_std / max(o_mean, 1.0)
    overflow_total = sum(overflows)

    print(f"  repeats:          {repeats}")
    print(f"  morphism_mean:    {m_mean:.2f}")
    print(f"  morphism_std:     {m_std:.2f}")
    print(f"  morphism_cv:      {m_cv:.6f}")
    print(f"  ops_mean:         {o_mean:.2f}")
    print(f"  ops_std:          {o_std:.2f}")
    print(f"  ops_cv:           {o_cv:.6f}")
    print(f"  overflow_total:   {overflow_total}")

    reliable = (m_cv < 0.02) and (o_cv < 0.30) and (overflow_total == 0)
    print(f"\n  Result: {'PASS' if reliable else 'FAIL'}\n")
    return {
        "repeats": repeats,
        "morphism_mean": m_mean,
        "morphism_std": m_std,
        "morphism_cv": m_cv,
        "ops_mean": o_mean,
        "ops_std": o_std,
        "ops_cv": o_cv,
        "overflow_total": overflow_total,
        "pass": reliable,
    }, reliable


# ═══════════════════════════════════════════════════════════════════════
# MAIN: RUN ALL TESTS & PRODUCE REPORT
# ═══════════════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(description="Verify C topo_engine library")
    parser.add_argument("--lib", type=str, default=None, help="Optional path to libtopo_engine.so")
    parser.add_argument(
        "--report",
        type=str,
        default=str(Path(__file__).resolve().parent / "verification_report.json"),
        help="Path to write JSON verification report",
    )
    args = parser.parse_args()

    if args.lib:
        get_lib(args.lib)
    else:
        get_lib()

    print("\n" + "═" * 70)
    print("  H2Q-Evo — Topological Pointer-Reuse Engine: Verification Report")
    print("  Scope: single-origin bounded BFS (max_steps=10), NOT full attention")
    print("═" * 70 + "\n")

    all_pass = True

    t1_pass = test_taylor_decay()
    all_pass &= t1_pass
    t2_pass = test_truncation_threshold()
    all_pass &= t2_pass
    t3_pass = test_small_network()
    all_pass &= t3_pass
    t3b_pass = test_safety_and_edge_cases()
    all_pass &= t3b_pass

    scaling_data, scaling_pass = test_scaling_analysis()
    all_pass &= scaling_pass

    t5_pass = test_truncation_effectiveness()
    all_pass &= t5_pass
    t6_pass = test_memory_efficiency()
    all_pass &= t6_pass
    t7_pass = test_collision_and_precision()
    all_pass &= t7_pass
    t8_pass = test_throughput()
    all_pass &= t8_pass

    comparison, comparison_pass, comparison_status = test_vs_dense_simulation()
    all_pass &= comparison_pass

    repeatability, repeatability_pass = test_repeatability()
    all_pass &= repeatability_pass

    n10k = next((r for r in scaling_data if r["N"] == 10000), None)
    n50k = next((r for r in scaling_data if r["N"] == 50000), None)
    non_monotone_note = (
        f"N=50000 visited {n50k['nodes_visited']} nodes vs N=10000 visited {n10k['nodes_visited']} nodes"
        if (n10k and n50k)
        else "see scaling table"
    )

    print("═" * 70)
    print("  VERIFICATION SUMMARY")
    print("═" * 70)

    summary = {
        "overall_pass": all_pass,
        "benchmark_scope": (
            "Single-origin bounded BFS from node 0 with precision in [2..8] and max_steps=10 "
            "(terminates by depth 3-6 due to Taylor truncation 1/s! < 1/2^p). "
            "NOT full-graph attention, NOT model training, and zero gradients exist in this script."
        ),
        "counting_semantics": (
            "morphism_count counts accepted (non-truncated) pointer jumps only; "
            "truncation_events counts pruned edge attempts (mutually exclusive, no double-counting). "
            "memory_bytes includes TopoNode structs, allocated edge_capacity slots, and the fixed BFSQueue buffer."
        ),
        "test_results": {
            "taylor_decay": bool(t1_pass),
            "truncation_threshold": bool(t2_pass),
            "small_network": bool(t3_pass),
            "safety_and_edge_cases": bool(t3b_pass),
            "scaling_local_bfs": bool(scaling_pass),
            "truncation_effectiveness": bool(t5_pass),
            "memory_efficiency": bool(t6_pass),
            "collision_and_precision_sweep": bool(t7_pass),
            "throughput": bool(t8_pass),
            "dense_comparison": bool(comparison_pass),
            "repeatability": bool(repeatability_pass),
        },
        "comparison_status": comparison_status,
        "scaling": scaling_data,
        "comparison": comparison,
        "repeatability": repeatability,
        "conclusion": {
            "scope": (
                f"Single-origin BFS stops by depth 3-6 ({non_monotone_note}); "
                "no training loop, gradients, or full-graph attention are measured here."
            ),
            "memory_accounting": (
                f"memory_efficiency={'PASS' if t6_pass else 'FAIL'} "
                "(includes node structs, edge_capacity arrays, and fixed 65,536-slot BFSQueue buffer)."
            ),
            "truncation": (
                f"truncation_effectiveness={'PASS' if t5_pass else 'FAIL'} "
                "(accepted morphisms and truncation_events are mutually exclusive)."
            ),
            "precision_sweep": (
                f"collision_and_precision_sweep={'PASS' if t7_pass else 'FAIL'} "
                "(uniform-precision sweep measures collision rate across p=2,4,6,8; "
                "propagate_from_origin itself only counts collisions and does not auto-expand nodes)."
            ),
            "dense_comparison": (
                f"status={comparison_status}, pass={bool(comparison_pass)}."
            ),
            "repeatability": (
                f"pass={bool(repeatability_pass)}, "
                f"morphism_cv={repeatability['morphism_cv']:.6f}, "
                f"ops_cv={repeatability['ops_cv']:.6f}, "
                f"overflow_total={repeatability['overflow_total']}."
            ),
        },
    }

    print(f"\n  Overall: {'ALL TESTS PASSED ✓' if all_pass else 'SOME TESTS FAILED ✗'}\n")

    report_path = Path(args.report)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  Report written to: {report_path}\n")

    print("═" * 70)
    print("  CONCLUSIONS")
    print("═" * 70)
    for key, val in summary["conclusion"].items():
        print(f"  • {key}: {val}")
    print()

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
