"""Use CI-PINN on a conservation law that is not in the paper.

This example adds the LWR traffic-flow model ``rho_t + (rho (1 - rho))_x = 0``
with traffic at density ``rho = 0.3`` running into a queue at ``rho = 0.8``
ahead of ``x = 0``.  The exact entropy solution is a shock that moves
backwards at speed -0.1 as the queue grows.  The script trains a small
CI-PINN on CPU and compares it with that solution.

    python examples/custom_conservation_law.py --output runs/lwr

Everything a new scalar law needs is in ``TrafficLWR`` below: the flux and
its first two derivatives, initial and boundary data, and a reference
solution for evaluation.  Systems follow ``ci_pinn.problems.Euler1D``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from ci_pinn import train
from ci_pinn.problems import PROBLEMS, ScalarLaw1D
from ci_pinn.reference import WaveInfo


@dataclass
class TrafficLWR(ScalarLaw1D):
    """``rho_t + f(rho)_x = 0`` with ``f = rho (1 - rho)`` on ``x in [-1, 1]``."""

    rho_left: float = 0.3
    rho_right: float = 0.8
    t_final: float = 1.0
    name = "traffic_lwr"
    state_names = ("rho",)
    conserved_names = ("rho",)

    def __post_init__(self):
        self.lower = (0.0, -1.0)
        self.upper = (float(self.t_final), 1.0)

    # flux and its derivatives (torch tensors)
    def f(self, u):
        return u * (1.0 - u)

    def f_prime(self, u):
        return 1.0 - 2.0 * u

    def f_second(self, u):
        return -2.0 * u.new_ones(u.shape)

    # data (numpy)
    def initial_state(self, x):
        return np.where(np.asarray(x)[:, 0] < 0.0, self.rho_left, self.rho_right)[:, None]

    def boundary_state(self, t, x):
        return self.initial_state(x)

    def reference(self, grid):
        # rho_left < rho_right with a concave flux: a shock of speed (f_L - f_R) / (rho_L - rho_R)
        rl, rr = self.rho_left, self.rho_right
        s = (rl * (1 - rl) - rr * (1 - rr)) / (rl - rr)
        T, X = np.meshgrid(grid["t"], grid["x"], indexing="ij")
        rho = np.where(X < s * T, rl, rr)
        return {"rho": rho}, WaveInfo(shocks={"shock": lambda tt: s * np.asarray(tt, float)})

    def describe(self):
        return {"name": self.name, "rho_left": self.rho_left, "rho_right": self.rho_right}


# make it available to configurations and checkpoints by name
PROBLEMS["traffic_lwr"] = TrafficLWR

CONFIG = {
    "problem": {"name": "traffic_lwr"},
    "model": {"architecture": "two_networks", "state_hidden": [24, 24, 24, 24],
              "potential_hidden": [24, 24, 24, 24]},
    "loss": {"lambda_ibc": 1.0, "lambda_phy": 1.0, "lambda_cpl": 1.0, "lambda_ent": 0.01, "lambda_str": 0.01},
    "sampling": {"n_collocation": 3000, "n_initial": 200, "n_boundary": 100, "include_ibc_in_collocation": True},
    "stages": [{"optimizer": "adam", "steps": 500, "lr": 2e-3},
               {"optimizer": "lbfgs", "max_iter": 500, "history_size": 50, "tolerance_grad": 1e-7}],
    "evaluation": {"grid": {"nt": 50, "nx": 200}},
    "log_every": 100,
    "seed": 0,
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", default="runs/lwr")
    args = p.parse_args(argv)
    summary = train(CONFIG, args.output, device="cpu")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
