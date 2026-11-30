"""Collocation and initial/boundary training points."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import qmc

from .problems import ConservationLaw


def collocation_points(problem: ConservationLaw, n: int, seed: int, method: str = "lhs") -> np.ndarray:
    """``n`` interior points ``(t, x[, y])`` in the space-time box (uniform design)."""
    lo = np.asarray(problem.lower, float)
    hi = np.asarray(problem.upper, float)
    rng = np.random.default_rng(seed)
    if method == "lhs":
        unit = qmc.LatinHypercube(d=len(lo), seed=rng).random(n)
    elif method == "uniform":
        unit = rng.random((n, len(lo)))
    else:
        raise ValueError(f"unknown sampling method {method!r}")
    return lo + (hi - lo) * unit


def ibc_points(problem: ConservationLaw, n_initial: int, n_boundary: int, seed: int
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Initial-line and spatial-boundary points with their target primitive states.

    Boundary points are spread over the ``2 d`` faces of the spatial box and
    are only used when the problem defines :meth:`boundary_state`.
    """
    rng = np.random.default_rng(seed + 1)
    lo = np.asarray(problem.lower, float)
    hi = np.asarray(problem.upper, float)
    d = problem.spatial_dim
    zs, ws = [], []
    if n_initial > 0:
        x = lo[1:] + (hi[1:] - lo[1:]) * rng.random((n_initial, d))
        z = np.concatenate([np.full((n_initial, 1), lo[0]), x], axis=1)
        zs.append(z)
        ws.append(problem.initial_state(x))
    if n_boundary > 0:
        t = lo[0] + (hi[0] - lo[0]) * rng.random(n_boundary)
        x = lo[1:] + (hi[1:] - lo[1:]) * rng.random((n_boundary, d))
        face = rng.integers(0, 2 * d, n_boundary)
        for f in range(2 * d):
            sel = face == f
            x[sel, f // 2] = lo[1 + f // 2] if f % 2 == 0 else hi[1 + f // 2]
        target = problem.boundary_state(t, x)
        if target is not None:
            zs.append(np.concatenate([t[:, None], x], axis=1))
            ws.append(np.asarray(target, float))
    if not zs:
        raise ValueError("no initial/boundary points requested")
    return np.concatenate(zs), np.concatenate(ws)


def training_points(problem: ConservationLaw, spec: Dict[str, object], seed: int):
    """Collocation points, IBC points and IBC targets from a ``sampling`` config block."""
    n_f = int(spec["n_collocation"])
    n_i = int(spec.get("n_initial", 0))
    n_b = int(spec.get("n_boundary", 0))
    z_f = collocation_points(problem, n_f, seed, spec.get("method", "lhs"))
    z_b, w_b = ibc_points(problem, n_i, n_b, seed)
    if spec.get("include_ibc_in_collocation", False):
        z_f = np.concatenate([z_f, z_b])
    return z_f.astype(np.float32), z_b.astype(np.float32), w_b.astype(np.float32)
