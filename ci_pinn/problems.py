"""Conservation laws used in the paper, written for CI-PINN.

Every problem maps a batch of *primitive* states ``w`` (the state-network
output) to

* conserved variables ``q(w)``                     shape ``(N, m)``,
* directional fluxes ``F_j(q(w))``                 shape ``(N, m, d)``,
* an entropy-production density                  shape ``(N,)``, whose
  positive part is the entropy-inequality violation penalised in Eq. (5),
* a compression indicator ``-div v``             shape ``(N,)``, used by the
  adaptive strong-form mask ``w = sigmoid(k ReLU(-div v))``.

Coordinates are always ordered ``z = (t, x)`` in 1D and ``z = (t, x, y)``
in 2D.  ``dw`` denotes the Jacobian of ``w`` with respect to ``z`` with
shape ``(N, n_state, 1 + d)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from . import reference as ref

Tensor = torch.Tensor


def _positive(x: Tensor, eps: float = 1e-6) -> Tensor:
    return torch.clamp(x, min=eps)


class ConservationLaw:
    """Base class.  Subclasses fill in the class attributes and methods."""

    name: str = ""
    spatial_dim: int = 1
    state_names: Tuple[str, ...] = ()
    conserved_names: Tuple[str, ...] = ()
    lower: Tuple[float, ...] = ()   # (t0, x0[, y0])
    upper: Tuple[float, ...] = ()   # (T, x1[, y1])

    # ---- sizes -----------------------------------------------------------
    @property
    def n_state(self) -> int:
        return len(self.state_names)

    @property
    def n_conserved(self) -> int:
        return len(self.conserved_names)

    @property
    def n_potential(self) -> int:
        return self.n_conserved * self.spatial_dim

    @property
    def diameter(self) -> float:
        lo = np.asarray(self.lower[1:], float)
        hi = np.asarray(self.upper[1:], float)
        return float(np.linalg.norm(hi - lo))

    # ---- physics (torch) ---------------------------------------------------
    def to_conserved(self, w: Tensor) -> Tensor:
        raise NotImplementedError

    def flux(self, w: Tensor) -> Tensor:
        raise NotImplementedError

    def entropy_production(self, w: Tensor, dw: Tensor) -> Tensor:
        raise NotImplementedError

    def compression(self, w: Tensor, dw: Tensor) -> Tensor:
        raise NotImplementedError

    # ---- data (numpy) ------------------------------------------------------
    def initial_state(self, x: np.ndarray) -> np.ndarray:
        """Primitive state at ``t = lower[0]`` for spatial points ``x (N, d)``."""
        raise NotImplementedError

    def boundary_state(self, t: np.ndarray, x: np.ndarray) -> Optional[np.ndarray]:
        """Primitive state on the spatial boundary, or ``None`` if not imposed."""
        return None

    def reference(self, grid: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], object]:
        """Reference primitive fields on an evaluation grid and wave information."""
        raise NotImplementedError

    def eval_grid(self, **kwargs) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def describe(self) -> Dict[str, object]:
        return {"name": self.name}


# ---------------------------------------------------------------------------
# Scalar 1D laws
# ---------------------------------------------------------------------------


class ScalarLaw1D(ConservationLaw):
    """Scalar law ``u_t + f(u)_x = 0``: subclasses give ``f``, ``f'`` and ``f''`` plus data."""

    spatial_dim = 1
    state_names = ("u",)
    conserved_names = ("u",)

    def f(self, u: Tensor) -> Tensor:
        raise NotImplementedError

    def f_prime(self, u: Tensor) -> Tensor:
        raise NotImplementedError

    def f_second(self, u: Tensor) -> Tensor:
        raise NotImplementedError

    def to_conserved(self, w):
        return w

    def flux(self, w):
        return self.f(w).unsqueeze(-1)  # (N, 1, 1)

    def entropy_production(self, w, dw):
        # eta = u^2/2, phi' = eta' f' = u f'(u):  d_t eta + d_x phi = u (u_t + f'(u) u_x)
        u = w[:, 0]
        u_t, u_x = dw[:, 0, 0], dw[:, 0, 1]
        return u * (u_t + self.f_prime(u) * u_x)

    def compression(self, w, dw):
        # -d_x lambda(u) with characteristic speed lambda = f'(u)
        return -self.f_second(w[:, 0]) * dw[:, 0, 1]

    def eval_grid(self, nt: int = 100, nx: int = 255, t_start: Optional[float] = None):
        t0 = self.lower[0] if t_start is None else t_start
        t = np.linspace(t0, self.upper[0], nt)
        a, b = self.lower[1], self.upper[1]
        x = a + (np.arange(nx) + 0.5) * (b - a) / nx
        return {"t": t, "x": x}


@dataclass
class Burgers1D(ScalarLaw1D):
    """Inviscid Burgers ``u_t + (u^2/2)_x = 0`` with a square-wave initial condition.

    Appendix I.1: ``u(x, 0) = 1`` on ``(-0.5, 0)`` and ``0`` elsewhere on
    ``x in [-1, 1]``; the evaluation window is ``t in [0, 1]``.
    """

    t_final: float = 1.0
    name = "burgers"

    def __post_init__(self):
        self.lower = (0.0, -1.0)
        self.upper = (float(self.t_final), 1.0)

    def f(self, u):
        return 0.5 * u * u

    def f_prime(self, u):
        return u

    def f_second(self, u):
        return torch.ones_like(u)

    def initial_state(self, x):
        x = np.asarray(x)[:, 0]
        return np.where((x > -0.5) & (x < 0.0), 1.0, 0.0)[:, None]

    def boundary_state(self, t, x):
        return np.zeros((len(t), 1))

    def reference(self, grid):
        T, X = np.meshgrid(grid["t"], grid["x"], indexing="ij")
        u, info = ref.burgers_square_exact(T, X)
        return {"u": u}, info

    def eval_grid(self, nt: int = 100, nx: int = 255, t_start: Optional[float] = 0.01):
        return super().eval_grid(nt=nt, nx=nx, t_start=t_start)

    def describe(self):
        return {"name": self.name, "t_final": self.t_final}


@dataclass
class BuckleyLeverett1D(ScalarLaw1D):
    """Buckley--Leverett ``u_t + f(u)_x = 0``, ``f = u^2 / (u^2 + M (1-u)^2)``.

    Appendix I.2: ``M = 1/4``, ``u = 1`` on ``[-1, -0.5]`` and ``0`` on
    ``(-0.5, 1]``; the evaluation window is ``t in [0, 0.8]``.
    """

    M: float = 0.25
    t_final: float = 0.8
    name = "buckley_leverett"

    def __post_init__(self):
        self.lower = (0.0, -1.0)
        self.upper = (float(self.t_final), 1.0)

    def _den(self, u):
        return u * u + self.M * (1.0 - u) ** 2

    def f(self, u):
        return u * u / self._den(u)

    def f_prime(self, u):
        return 2.0 * self.M * u * (1.0 - u) / self._den(u) ** 2

    def f_second(self, u):
        D = self._den(u)
        dD = 2.0 * u - 2.0 * self.M * (1.0 - u)
        return 2.0 * self.M * ((1.0 - 2.0 * u) * D - 2.0 * u * (1.0 - u) * dD) / D ** 3

    def initial_state(self, x):
        x = np.asarray(x)[:, 0]
        return np.where(x <= -0.5, 1.0, 0.0)[:, None]

    def boundary_state(self, t, x):
        x = np.asarray(x)[:, 0]
        return np.where(x < 0.0, 1.0, 0.0)[:, None]

    def reference(self, grid):
        T, X = np.meshgrid(grid["t"], grid["x"], indexing="ij")
        u, info = ref.buckley_leverett_exact(T, X, M=self.M)
        return {"u": u}, info

    def eval_grid(self, nt: int = 81, nx: int = 255, t_start: Optional[float] = None):
        return super().eval_grid(nt=nt, nx=nx, t_start=t_start)

    def describe(self):
        return {"name": self.name, "M": self.M, "t_final": self.t_final}


# ---------------------------------------------------------------------------
# Euler equations
# ---------------------------------------------------------------------------


_EULER_CASES = {
    # case: (Riemann problem, final time of the evaluation window)
    "sod": (ref.SOD_TYPE, 0.24),
    "lax": (ref.LAX, 0.18),
}


@dataclass
class Euler1D(ConservationLaw):
    """1D Euler shock tubes (Appendix I.3) with primitive state ``(rho, u, p)``.

    ``case="sod"`` is the Sod-type tube ``(3, 0, 3) | (1, 0, 1)`` used in the
    paper (not the textbook ``(1, 0, 1) | (0.125, 0, 0.1)``); ``case="lax"``
    is the Lax tube.  ``x in [0, 1]``, diaphragm at ``x = 0.5``,
    ``gamma = 1.4``.  The default windows are ``t <= 0.24`` (Sod) and
    ``t <= 0.18`` (Lax).
    """

    case: str = "sod"
    gamma: float = 1.4
    t_final: Optional[float] = None
    name = "euler1d"
    spatial_dim = 1
    state_names = ("rho", "u", "p")
    conserved_names = ("rho", "rho_u", "E")

    def __post_init__(self):
        if self.case not in _EULER_CASES:
            raise ValueError(f"unknown Euler case {self.case!r}; choose from {sorted(_EULER_CASES)}")
        self.riemann, default_t = _EULER_CASES[self.case]
        if self.t_final is None:
            self.t_final = default_t
        self.lower = (0.0, 0.0)
        self.upper = (float(self.t_final), 1.0)

    def to_conserved(self, w):
        rho, u, p = w[:, 0], w[:, 1], w[:, 2]
        E = p / (self.gamma - 1.0) + 0.5 * rho * u * u
        return torch.stack([rho, rho * u, E], dim=1)

    def flux(self, w):
        rho, u, p = w[:, 0], w[:, 1], w[:, 2]
        E = p / (self.gamma - 1.0) + 0.5 * rho * u * u
        F = torch.stack([rho * u, rho * u * u + p, u * (E + p)], dim=1)
        return F.unsqueeze(-1)

    def entropy_production(self, w, dw):
        # specific entropy s = (ln p - gamma ln rho)/(gamma - 1); admissible: s_t + u s_x >= 0.
        # Production density -rho (s_t + u s_x).
        g = self.gamma
        rho, u, p = _positive(w[:, 0]), w[:, 1], _positive(w[:, 2])
        s_t = (dw[:, 2, 0] / p - g * dw[:, 0, 0] / rho) / (g - 1.0)
        s_x = (dw[:, 2, 1] / p - g * dw[:, 0, 1] / rho) / (g - 1.0)
        return -rho * (s_t + u * s_x)

    def compression(self, w, dw):
        return -dw[:, 1, 1]

    def initial_state(self, x):
        x = np.asarray(x)[:, 0]
        L = np.asarray(self.riemann.left)
        R = np.asarray(self.riemann.right)
        return np.where((x < self.riemann.x0)[:, None], L[None, :], R[None, :])

    def boundary_state(self, t, x):
        return self.initial_state(x)

    def reference(self, grid):
        T, X = np.meshgrid(grid["t"], grid["x"], indexing="ij")
        out = self.riemann.sample(T, X)
        return {k: out[k] for k in self.state_names}, self.riemann.wave_info()

    def eval_grid(self, nt: Optional[int] = None, nx: int = 500):
        nt = nt or int(round(self.t_final / 0.002)) + 1
        return {"t": np.linspace(0.0, self.t_final, nt), "x": (np.arange(nx) + 0.5) / nx}

    def describe(self):
        return {"name": self.name, "case": self.case, "gamma": self.gamma, "t_final": self.t_final}


class SystemLaw2D(ConservationLaw):
    spatial_dim = 2
    fv_system = ""

    def eval_grid(self, nt: int = 16, nx: int = 128, ny: Optional[int] = None):
        ny = ny or nx
        (t0, x0, y0), (t1, x1, y1) = self.lower, self.upper
        return {
            "t": np.linspace(t0, t1, nt),
            "x": x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx,
            "y": y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny,
        }

    def _q0(self, x, y):
        raise NotImplementedError

    def _primitive_from_q(self, q):
        raise NotImplementedError

    def reference(self, grid, cfl: float = 0.4):
        """Finite-volume reference on the evaluation grid (square cells required)."""
        x, y, t = grid["x"], grid["y"], grid["t"]
        dx = float(x[1] - x[0])
        if not np.isclose(dx, float(y[1] - y[0])):
            raise ValueError("the finite-volume reference needs square cells")
        q = ref.fv_solve_2d(self.fv_system, self._q0(x, y), dx, t, cfl=cfl, **self._fv_kwargs())
        prim = self._primitive_from_q(q)  # each (nt, nx, ny)
        return prim, None

    def _fv_kwargs(self):
        return {}


@dataclass
class Euler2D(SystemLaw2D):
    """2D Euler four-quadrant Riemann problem, Eq. (28), on ``[0, 1]^2``.

    The state is ``(rho, u, v, p)`` and ``gamma = 1.4``.
    """

    gamma: float = 1.4
    t_final: float = 0.2
    name = "euler2d"
    state_names = ("rho", "u", "v", "p")
    conserved_names = ("rho", "rho_u", "rho_v", "E")
    fv_system = "euler"

    def __post_init__(self):
        self.lower = (0.0, 0.0, 0.0)
        self.upper = (float(self.t_final), 1.0, 1.0)

    def _energy(self, rho, u, v, p):
        return p / (self.gamma - 1.0) + 0.5 * rho * (u * u + v * v)

    def to_conserved(self, w):
        rho, u, v, p = w.unbind(1)
        return torch.stack([rho, rho * u, rho * v, self._energy(rho, u, v, p)], dim=1)

    def flux(self, w):
        rho, u, v, p = w.unbind(1)
        E = self._energy(rho, u, v, p)
        Fx = torch.stack([rho * u, rho * u * u + p, rho * u * v, u * (E + p)], dim=1)
        Fy = torch.stack([rho * v, rho * u * v, rho * v * v + p, v * (E + p)], dim=1)
        return torch.stack([Fx, Fy], dim=-1)

    def entropy_production(self, w, dw):
        g = self.gamma
        rho, u, v, p = _positive(w[:, 0]), w[:, 1], w[:, 2], _positive(w[:, 3])
        ds = [(dw[:, 3, k] / p - g * dw[:, 0, k] / rho) / (g - 1.0) for k in range(3)]
        return -rho * (ds[0] + u * ds[1] + v * ds[2])

    def compression(self, w, dw):
        return -(dw[:, 1, 1] + dw[:, 2, 2])

    def initial_state(self, xy):
        X, Y = np.asarray(xy)[:, 0], np.asarray(xy)[:, 1]
        rho = np.select([(X < 0.5) & (Y > 0.5), (X >= 0.5) & (Y > 0.5), (X < 0.5) & (Y <= 0.5)],
                        [2.0, 1.0, 1.0], 3.0)
        u = np.where(Y > 0.5, 0.75, -0.75)
        v = np.where(X < 0.5, 0.5, -0.5)
        return np.stack([rho, u, v, np.ones_like(rho)], axis=1)

    def _q0(self, x, y):
        return ref.euler2d_riemann_initial(x, y, self.gamma)

    def _primitive_from_q(self, q):
        rho = q[:, 0]
        u, v = q[:, 1] / rho, q[:, 2] / rho
        p = (self.gamma - 1.0) * (q[:, 3] - 0.5 * rho * (u * u + v * v))
        return {"rho": rho, "u": u, "v": v, "p": p}

    def _fv_kwargs(self):
        return {"gamma": self.gamma}

    def describe(self):
        return {"name": self.name, "gamma": self.gamma, "t_final": self.t_final}


@dataclass
class ShallowWater2D(SystemLaw2D):
    """2D shallow-water radial dam break (Appendix I.5) with state ``(h, u, v)``.

    ``h = 2`` inside a circle of radius 0.5 and ``1`` outside, at rest, on
    ``[-half_width, half_width]^2``.
    """

    g: float = 1.0
    t_final: float = 0.3
    radius: float = 0.5
    half_width: float = 1.0
    name = "swe2d"
    state_names = ("h", "u", "v")
    conserved_names = ("h", "hu", "hv")
    fv_system = "swe"

    def __post_init__(self):
        a = float(self.half_width)
        self.lower = (0.0, -a, -a)
        self.upper = (float(self.t_final), a, a)

    def to_conserved(self, w):
        h, u, v = w.unbind(1)
        return torch.stack([h, h * u, h * v], dim=1)

    def flux(self, w):
        h, u, v = w.unbind(1)
        pres = 0.5 * self.g * h * h
        Fx = torch.stack([h * u, h * u * u + pres, h * u * v], dim=1)
        Fy = torch.stack([h * v, h * u * v, h * v * v + pres], dim=1)
        return torch.stack([Fx, Fy], dim=-1)

    def entropy_production(self, w, dw):
        # eta = h|v|^2/2 + g h^2/2, phi = (eta + g h^2/2) v; for smooth states
        # d_t eta + div phi = sum_k eta'_k (strong residual)_k, computed by the chain rule.
        g = self.g
        h, u, v = w[:, 0], w[:, 1], w[:, 2]
        eta = 0.5 * h * (u * u + v * v) + 0.5 * g * h * h
        # derivatives of eta and phi with respect to (t, x, y) through the primitive Jacobian
        deta_dw = torch.stack([0.5 * (u * u + v * v) + g * h, h * u, h * v], dim=1)  # (N, 3)
        eta_t = (deta_dw * dw[:, :, 0]).sum(1)
        pres = 0.5 * g * h * h
        A = eta + pres
        dA_dw = deta_dw + torch.stack([g * h, torch.zeros_like(h), torch.zeros_like(h)], dim=1)
        phix_x = (dA_dw * dw[:, :, 1]).sum(1) * u + A * dw[:, 1, 1]
        phiy_y = (dA_dw * dw[:, :, 2]).sum(1) * v + A * dw[:, 2, 2]
        return eta_t + phix_x + phiy_y

    def compression(self, w, dw):
        return -(dw[:, 1, 1] + dw[:, 2, 2])

    def initial_state(self, xy):
        xy = np.asarray(xy)
        r = np.hypot(xy[:, 0], xy[:, 1])
        h = np.where(r <= self.radius, 2.0, 1.0)
        return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=1)

    def _q0(self, x, y):
        return ref.swe_dam_break_initial(x, y, radius=self.radius)

    def _primitive_from_q(self, q):
        h = q[:, 0]
        return {"h": h, "u": q[:, 1] / h, "v": q[:, 2] / h}

    def _fv_kwargs(self):
        return {"g": self.g}

    def describe(self):
        return {"name": self.name, "g": self.g, "t_final": self.t_final,
                "radius": self.radius, "half_width": self.half_width}


PROBLEMS = {
    "burgers": Burgers1D,
    "buckley_leverett": BuckleyLeverett1D,
    "euler1d": Euler1D,
    "euler2d": Euler2D,
    "swe2d": ShallowWater2D,
}


def make_problem(spec: Dict[str, object]) -> ConservationLaw:
    """Build a problem from ``{"name": ..., **parameters}``."""
    spec = dict(spec)
    name = spec.pop("name")
    if name not in PROBLEMS:
        raise ValueError(f"unknown problem {name!r}; choose from {sorted(PROBLEMS)}")
    return PROBLEMS[name](**spec)
