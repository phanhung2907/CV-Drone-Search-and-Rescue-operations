"""Minimal stand-in for the `lap` package used by Ultralytics' ByteTrack (lap.lapjv only).

The organisers' environment (requirements-baseline.txt) has no `lap`; without it Ultralytics tries
to pip-install it at run time. This shim keeps everything offline: the same assignment is solved
with Ultralytics' own `linear_sum_assignment` (SciPy if present, else pure NumPy), then pairs whose
cost exceeds `cost_limit` are dropped, which is what lapjv(extend_cost=True, cost_limit=t) returns.
"""
import numpy as np

__version__ = "0.5.12"


def lapjv(cost, extend_cost=True, cost_limit=np.inf, return_cost=True):
    from ultralytics.utils.ops import linear_sum_assignment
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    x = -np.ones(n, dtype=int)
    y = -np.ones(m, dtype=int)
    total = 0.0
    if n and m:
        c = np.where(cost > cost_limit, cost_limit + 1e6, cost)   # forbidden pairs: never preferred
        rows, cols = linear_sum_assignment(c)
        for r, k in zip(rows, cols):
            if cost[r, k] <= cost_limit:
                x[r], y[k] = k, r
                total += cost[r, k]
    return (total, x, y) if return_cost else (x, y)
