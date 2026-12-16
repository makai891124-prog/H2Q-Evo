"""Analytical witnesses plus an optional probe of the audited source."""

import sys
from math import isclose

scores = (0.56, 0.76, 0.56)
strict = (0.60, 0.80, 0.60)
floors = (0.30, 0.60, 0.40)
relaxed = tuple(max(f, t - 0.05) for t, f in zip(strict, floors, strict=True))
assert not all(x >= t for x, t in zip(scores, strict, strict=True))
assert all(x >= t for x, t in zip(scores, relaxed, strict=True))
assert int(0 or 1) == 1  # recovery status line
for x in range(-5, 6):
    for y in range(-5, 6):
        assert x * x * y * y - (x * y) ** 2 == 0
assert isclose((0.5**1.5) * (0.25**1.25), 1 / 16)
print("strict fails, relaxed passes; 121 singular outer products")

if len(sys.argv) > 1:
    # Optional: run only against a trusted checkout. Avoid GPU startup or training.
    import importlib.util
    import os
    from pathlib import Path

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(1)
    torch.manual_seed(1337)
    path = Path(sys.argv[1]) / "h2q_project/das_core.py"
    spec = importlib.util.spec_from_file_location("audit_target", path)
    repo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repo)

    group = repo.Z2Group()
    one = torch.ones(1)
    assert torch.equal(group.compose(torch.zeros(1), one), torch.zeros(1))
    metric = repo.MetricInvariantSystem(2)
    d = metric.compute_invariant_metric(torch.tensor([3.0, 4.0]), torch.zeros(2))
    assert torch.equal(d, torch.tensor([3.0, 4.0]))
    print("CPU source: zero composed with one is zero; distance output", d.tolist())
