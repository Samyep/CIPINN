"""Reference solutions for the CI-PINN benchmarks (NumPy only).

The 1D benchmarks have exact entropy solutions, which are evaluated here in
closed form:

* inviscid Burgers with a square-wave initial condition,
* Buckley--Leverett with a Riemann initial condition (Welge construction),
* the Euler equations with Riemann (shock-tube) data (exact Riemann solver,
  Toro 2009, Ch. 4).

The 2D benchmarks have no closed form.  :func:`fv_solve_2d` is a
second-order finite-volume solver (MUSCL reconstruction with a minmod
limiter, HLL fluxes, SSP-RK2 time stepping) used to produce the reference
fields for the 2D Euler Riemann problem and the 2D shallow-water dam break.

Every function returns *wave information* (shock locations, rarefaction
fans) alongside the solution where it is available, because the regional
metrics of Appendix G need it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

Array = np.ndarray


# ---------------------------------------------------------------------------
# Scalar laws
# ---------------------------------------------------------------------------


@dataclass
class WaveInfo:
    """Space-time geometry of the elementary waves of a 1D solution.

    ``shocks`` maps a name to a function ``t -> x_s(t)``.  ``fans`` maps a
    name to a pair of functions ``(t -> x_left(t), t -> x_right(t))``
    bounding a rarefaction fan.  ``contacts`` is used by the Euler system.
    """

    shocks: Dict[str, Callable[[Array], Array]] = field(default_factory=dict)
    fans: Dict[str, Tuple[Callable[[Array], Array], Callable[[Array], Array]]] = field(
        default_factory=dict
    )
    contacts: Dict[str, Callable[[Array], Array]] = field(default_factory=dict)


def burgers_square_exact(t: Array, x: Array, left: float = -0.5, right: float = 0.0,
                         height: float = 1.0) -> Tuple[Array, WaveInfo]:
    """Entropy solution of ``u_t + (u^2/2)_x = 0`` for a square wave.

    The initial condition is ``u = height`` on ``(left, right)`` and zero
    elsewhere.  A rarefaction leaves ``x = left`` and a shock of speed
    ``height/2`` leaves ``x = right``.  The fan head reaches the shock at
    ``t* = 2 (right - left) / height``; after that the shock decays as
    ``x_s(t) = left + sqrt(2 height (right - left) t)``.  ``t`` and ``x`` are
    broadcast against each other.
    """
    t, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(x, float))
    a = float(height)
    width = right - left
    t_star = 2.0 * width / a
    ts = np.maximum(t, 1e-300)
    xs = np.where(t <= t_star, right + 0.5 * a * t, left + np.sqrt(2.0 * a * width * ts))
    fan_head = left + a * t
    u = np.zeros_like(x)
    in_fan = (x > left) & (x < np.minimum(fan_head, xs)) & (t > 0)
    u = np.where(in_fan, (x - left) / ts, u)
    plateau = (x >= fan_head) & (x < xs)
    u = np.where(plateau, a, u)
    u = np.where((t == 0) & (x > left) & (x < right), a, u)

    def shock(tt):
        tt = np.asarray(tt, float)
        return np.where(tt <= t_star, right + 0.5 * a * tt,
                        left + np.sqrt(2.0 * a * width * np.maximum(tt, 0)))

    def fan_r(tt):
        tt = np.asarray(tt, float)
        return np.minimum(left + a * tt, shock(tt))

    info = WaveInfo(shocks={"shock": shock}, fans={"fan": (lambda tt: left + 0 * np.asarray(tt), fan_r)})
    return u, info


def bl_flux(u: Array, M: float = 0.25) -> Array:
    """Buckley--Leverett fractional flow ``u^2 / (u^2 + M (1-u)^2)``."""
    return u ** 2 / (u ** 2 + M * (1.0 - u) ** 2)


def bl_flux_prime(u: Array, M: float = 0.25) -> Array:
    den = u ** 2 + M * (1.0 - u) ** 2
    return 2.0 * M * u * (1.0 - u) / den ** 2


def bl_welge_state(M: float = 0.25) -> float:
    """Shock state ``u*`` with ``f'(u*) = f(u*) / u*`` (Welge tangent)."""
    g = lambda u: bl_flux_prime(u, M) - bl_flux(u, M) / u
    return brentq(g, 1e-6, 1.0 - 1e-9)


def buckley_leverett_exact(t: Array, x: Array, M: float = 0.25, x0: float = -0.5,
                           u_left: float = 1.0) -> Tuple[Array, WaveInfo]:
    """Entropy solution of the Buckley--Leverett Riemann problem.

    Initial data ``u = u_left`` for ``x <= x0`` and ``0`` for ``x > x0``
    (``u_left = 1`` in the paper).  The solution is a rarefaction from
    ``u_left`` down to the Welge state ``u*`` attached to a shock from ``u*``
    to ``0`` travelling at speed ``f(u*) / u*``.
    """
    if u_left != 1.0:
        raise NotImplementedError("only u_left = 1 is implemented")
    t, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(x, float))
    us = bl_welge_state(M)
    speed = bl_flux(us, M) / us
    ts = np.maximum(t, 1e-300)
    xi = (x - x0) / ts

    # invert f'(u) = xi on the decreasing branch u in [u*, 1]
    grid = np.linspace(us, 1.0, 20001)
    fp = bl_flux_prime(grid, M)  # decreasing from f'(u*) to 0
    order = np.argsort(fp)
    u_fan = np.interp(xi, fp[order], grid[order])

    u = np.where(xi <= 0.0, 1.0, np.where(xi < speed, u_fan, 0.0))
    u = np.where(t == 0, np.where(x <= x0, 1.0, 0.0), u)

    info = WaveInfo(
        shocks={"shock": lambda tt: x0 + speed * np.asarray(tt, float)},
        fans={"fan": (lambda tt: x0 + 0 * np.asarray(tt, float),
                      lambda tt: x0 + speed * np.asarray(tt, float))},
    )
    return u, info


# ---------------------------------------------------------------------------
# Euler Riemann problem (exact)
# ---------------------------------------------------------------------------


@dataclass
class EulerRiemann:
    left: Tuple[float, float, float]
    right: Tuple[float, float, float]
    gamma: float = 1.4
    x0: float = 0.5

    def __post_init__(self):
        g = self.gamma
        rl, ul, pl = self.left
        rr, ur, pr = self.right
        self.cl = np.sqrt(g * pl / rl)
        self.cr = np.sqrt(g * pr / rr)

        def fk(p, rho, pk, ck):
            if p > pk:
                A = 2.0 / ((g + 1.0) * rho)
                B = (g - 1.0) / (g + 1.0) * pk
                return (p - pk) * np.sqrt(A / (p + B))
            return 2.0 * ck / (g - 1.0) * ((p / pk) ** ((g - 1.0) / (2.0 * g)) - 1.0)

        func = lambda p: fk(p, rl, pl, self.cl) + fk(p, rr, pr, self.cr) + (ur - ul)
        self.p_star = brentq(func, 1e-10, 1e3)
        ps = self.p_star
        self.u_star = 0.5 * (ul + ur) + 0.5 * (fk(ps, rr, pr, self.cr) - fk(ps, rl, pl, self.cl))
        gm = (g - 1.0) / (g + 1.0)
        # left wave
        if ps > pl:
            self.left_kind = "shock"
            self.rho_star_l = rl * ((ps / pl + gm) / (gm * ps / pl + 1.0))
            self.s_left = ul - self.cl * np.sqrt((g + 1.0) / (2 * g) * ps / pl + (g - 1.0) / (2 * g))
        else:
            self.left_kind = "rarefaction"
            self.rho_star_l = rl * (ps / pl) ** (1.0 / g)
            self.head_l = ul - self.cl
            self.tail_l = self.u_star - self.cl * (ps / pl) ** ((g - 1.0) / (2 * g))
        # right wave
        if ps > pr:
            self.right_kind = "shock"
            self.rho_star_r = rr * ((ps / pr + gm) / (gm * ps / pr + 1.0))
            self.s_right = ur + self.cr * np.sqrt((g + 1.0) / (2 * g) * ps / pr + (g - 1.0) / (2 * g))
        else:
            self.right_kind = "rarefaction"
            self.rho_star_r = rr * (ps / pr) ** (1.0 / g)
            self.head_r = ur + self.cr
            self.tail_r = self.u_star + self.cr * (ps / pr) ** ((g - 1.0) / (2 * g))

    def sample(self, t: Array, x: Array) -> Dict[str, Array]:
        """Primitive variables ``rho, u, p`` at broadcast ``(t, x)``."""
        g = self.gamma
        rl, ul, pl = self.left
        rr, ur, pr = self.right
        t, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(x, float))
        s = (x - self.x0) / np.maximum(t, 1e-300)
        s = np.where(t > 0, s, np.where(x < self.x0, -np.inf, np.inf))
        rho = np.empty_like(s)
        u = np.empty_like(s)
        p = np.empty_like(s)
        left_of_contact = s <= self.u_star

        # ---- left of contact
        L = left_of_contact
        if self.left_kind == "shock":
            un = L & (s <= self.s_left)
            st = L & (s > self.s_left)
            rho[un], u[un], p[un] = rl, ul, pl
            rho[st], u[st], p[st] = self.rho_star_l, self.u_star, self.p_star
        else:
            un = L & (s <= self.head_l)
            st = L & (s > self.tail_l)
            fan = L & ~un & ~st
            rho[un], u[un], p[un] = rl, ul, pl
            rho[st], u[st], p[st] = self.rho_star_l, self.u_star, self.p_star
            c = 2.0 / (g + 1.0) * (self.cl + (g - 1.0) / 2.0 * (ul - s[fan]))
            u[fan] = 2.0 / (g + 1.0) * (self.cl + (g - 1.0) / 2.0 * ul + s[fan])
            rho[fan] = rl * (c / self.cl) ** (2.0 / (g - 1.0))
            p[fan] = pl * (c / self.cl) ** (2.0 * g / (g - 1.0))

        # ---- right of contact
        R = ~left_of_contact
        if self.right_kind == "shock":
            un = R & (s >= self.s_right)
            st = R & (s < self.s_right)
            rho[un], u[un], p[un] = rr, ur, pr
            rho[st], u[st], p[st] = self.rho_star_r, self.u_star, self.p_star
        else:
            un = R & (s >= self.head_r)
            st = R & (s < self.tail_r)
            fan = R & ~un & ~st
            rho[un], u[un], p[un] = rr, ur, pr
            rho[st], u[st], p[st] = self.rho_star_r, self.u_star, self.p_star
            c = 2.0 / (g + 1.0) * (self.cr - (g - 1.0) / 2.0 * (ur - s[fan]))
            u[fan] = 2.0 / (g + 1.0) * (-self.cr + (g - 1.0) / 2.0 * ur + s[fan])
            rho[fan] = rr * (c / self.cr) ** (2.0 / (g - 1.0))
            p[fan] = pr * (c / self.cr) ** (2.0 * g / (g - 1.0))
        return {"rho": rho, "u": u, "p": p}

    def wave_info(self) -> WaveInfo:
        x0 = self.x0
        info = WaveInfo()
        line = lambda c: (lambda tt: x0 + c * np.asarray(tt, float))
        if self.left_kind == "shock":
            info.shocks["left"] = line(self.s_left)
        else:
            info.fans["left"] = (line(self.head_l), line(self.tail_l))
        if self.right_kind == "shock":
            info.shocks["right"] = line(self.s_right)
        else:
            info.fans["right"] = (line(self.tail_r), line(self.head_r))
        info.contacts["contact"] = line(self.u_star)
        return info


SOD_TYPE = EulerRiemann(left=(3.0, 0.0, 3.0), right=(1.0, 0.0, 1.0))
"""The Sod-type tube of Appendix I.3.1: (rho, u, p) = (3, 0, 3) | (1, 0, 1)."""

LAX = EulerRiemann(left=(0.445, 0.698, 3.528), right=(0.5, 0.0, 0.571))
"""The Lax tube of Appendix I.3.2."""


# ---------------------------------------------------------------------------
# 2D finite-volume reference (Euler and shallow water)
# ---------------------------------------------------------------------------


def _minmod(a: Array, b: Array) -> Array:
    return np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _euler_prim(q: Array, gamma: float):
    rho = q[0]
    u = q[1] / rho
    v = q[2] / rho
    p = (gamma - 1.0) * (q[3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def _euler_flux(q: Array, axis: int, gamma: float):
    rho, u, v, p = _euler_prim(q, gamma)
    vn = u if axis == 0 else v
    F = np.empty_like(q)
    F[0] = rho * vn
    F[1] = q[1] * vn + (p if axis == 0 else 0.0)
    F[2] = q[2] * vn + (p if axis == 1 else 0.0)
    F[3] = (q[3] + p) * vn
    c = np.sqrt(np.maximum(gamma * p / rho, 0.0))
    return F, vn - c, vn + c


def _swe_flux(q: Array, axis: int, g: float):
    h = q[0]
    u = q[1] / h
    v = q[2] / h
    vn = u if axis == 0 else v
    F = np.empty_like(q)
    F[0] = h * vn
    F[1] = q[1] * vn + (0.5 * g * h * h if axis == 0 else 0.0)
    F[2] = q[2] * vn + (0.5 * g * h * h if axis == 1 else 0.0)
    c = np.sqrt(np.maximum(g * h, 0.0))
    return F, vn - c, vn + c


def _hll(qL, qR, flux, axis):
    FL, sLm, sLp = flux(qL, axis)
    FR, sRm, sRp = flux(qR, axis)
    sL = np.minimum(sLm, sRm)
    sR = np.maximum(sLp, sRp)
    Fhll = (sR * FL - sL * FR + sL * sR * (qR - qL)) / np.maximum(sR - sL, 1e-14)
    return np.where(sL >= 0, FL, np.where(sR <= 0, FR, Fhll)), np.maximum(np.abs(sL), np.abs(sR))


def fv_solve_2d(system: str, q0: Array, dx: float, t_out: Array, cfl: float = 0.4,
                gamma: float = 1.4, g: float = 1.0) -> Array:
    """Second-order HLL/MUSCL finite-volume solver on a uniform 2D grid.

    ``q0`` has shape ``(m, nx, ny)`` in conserved variables (``rho, rho u,
    rho v, E`` for ``system='euler'``; ``h, hu, hv`` for ``system='swe'``).
    Cells are square with side ``dx`` and boundaries are zero-gradient
    (outflow).  Returns the conserved state at each time in ``t_out`` with
    shape ``(len(t_out), m, nx, ny)``.
    """
    if system == "euler":
        flux = lambda q, a: _euler_flux(q, a, gamma)
    elif system == "swe":
        flux = lambda q, a: _swe_flux(q, a, g)
    else:
        raise ValueError(f"unknown system {system!r}")

    def sweep(q, axis):
        # move the sweep direction to array axis 1: shape (m, n, other)
        qa = np.moveaxis(q, axis + 1, 1)
        qp = np.concatenate([qa[:, :1], qa[:, :1], qa, qa[:, -1:], qa[:, -1:]], axis=1)
        d = np.diff(qp, axis=1)                       # n + 3 differences
        slope = _minmod(d[:, :-1], d[:, 1:])          # cells 1 .. n+2 of qp
        cells = qp[:, 1:-1]
        right_face = cells + 0.5 * slope              # value at the cell's right face
        left_face = cells - 0.5 * slope               # value at the cell's left face
        qL = right_face[:, :-1]                       # n + 1 interfaces
        qR = left_face[:, 1:]
        F, s = _hll(qL, qR, flux, axis)
        div = (F[:, 1:] - F[:, :-1]) / dx
        return np.moveaxis(div, 1, axis + 1), float(np.max(s))

    def rhs(q):
        dx_div, sx = sweep(q, 0)
        dy_div, sy = sweep(q, 1)
        return -(dx_div + dy_div), max(sx, sy)

    q = q0.astype(float).copy()
    t = 0.0
    snaps = []
    for t_target in np.asarray(t_out, float):
        while t < t_target - 1e-14:
            k1, smax = rhs(q)
            dt = min(cfl * dx / max(smax, 1e-12), t_target - t)
            q1 = q + dt * k1
            k2, _ = rhs(q1)
            q = 0.5 * (q + q1 + dt * k2)
            t += dt
        snaps.append(q.copy())
    return np.stack(snaps)


def euler2d_riemann_initial(x: Array, y: Array, gamma: float = 1.4) -> Array:
    """Conserved initial state of the four-quadrant problem in Eq. (28)."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    rho = np.select([(X < 0.5) & (Y > 0.5), (X >= 0.5) & (Y > 0.5), (X < 0.5) & (Y <= 0.5)],
                    [2.0, 1.0, 1.0], 3.0)
    u = np.where(Y > 0.5, 0.75, -0.75)
    v = np.where(X < 0.5, 0.5, -0.5)
    p = np.ones_like(X)
    E = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.stack([rho, rho * u, rho * v, E])


def swe_dam_break_initial(x: Array, y: Array, radius: float = 0.5, center=(0.0, 0.0),
                          h_in: float = 2.0, h_out: float = 1.0) -> Array:
    """Radial dam break of Appendix I.5.1: ``h = 2`` inside the circle, ``1`` outside."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    r = np.hypot(X - center[0], Y - center[1])
    h = np.where(r <= radius, h_in, h_out)
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)])
