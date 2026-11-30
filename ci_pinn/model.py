"""CI-PINN networks: a primitive (state) network and a potential network."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from .problems import ConservationLaw

_ACTIVATIONS = {"tanh": nn.Tanh, "sin": None, "gelu": nn.GELU, "silu": nn.SiLU}


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class MLP(nn.Module):
    """Fully connected network ``in_dim -> hidden... -> out_dim``."""

    def __init__(self, in_dim: int, hidden: Sequence[int], out_dim: int, activation: str = "tanh"):
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}")
        act = Sine if activation == "sin" else _ACTIVATIONS[activation]
        dims = [in_dim, *hidden]
        layers: List[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), act()]
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class CIPINN(nn.Module):
    """Coupled Integral PINN (Section 3, Figure 1).

    ``state(z)`` returns the primitive variables ``u~(z)`` and
    ``potential(z)`` the integral potentials ``S~(z)`` with ``m * d``
    channels ordered ``S[:, k * d + j] = S_{k, j}`` (conserved variable
    ``k``, spatial direction ``j``).

    ``architecture="two_networks"`` is the formulation of the paper.
    ``architecture="shared"`` uses one network with ``n_state + m d``
    outputs.
    Inputs are affinely mapped from the box ``[lower, upper]`` to
    ``[-1, 1]`` when ``normalize_inputs`` is true.
    """

    def __init__(self, problem: ConservationLaw, state_hidden: Sequence[int],
                 potential_hidden: Optional[Sequence[int]] = None, activation: str = "tanh",
                 architecture: str = "two_networks", normalize_inputs: bool = True):
        super().__init__()
        self.in_dim = 1 + problem.spatial_dim
        self.n_state = problem.n_state
        self.n_potential = problem.n_potential
        self.architecture = architecture
        self.normalize_inputs = bool(normalize_inputs)
        self.register_buffer("lower", torch.tensor(problem.lower, dtype=torch.float32))
        self.register_buffer("upper", torch.tensor(problem.upper, dtype=torch.float32))
        if architecture == "two_networks":
            self.state_net = MLP(self.in_dim, state_hidden, self.n_state, activation)
            self.potential_net = MLP(self.in_dim, potential_hidden or state_hidden,
                                     self.n_potential, activation)
        elif architecture == "shared":
            self.shared_net = MLP(self.in_dim, state_hidden, self.n_state + self.n_potential, activation)
        else:
            raise ValueError(f"unknown architecture {architecture!r}")

    def _scale(self, z):
        if not self.normalize_inputs:
            return z
        return 2.0 * (z - self.lower) / (self.upper - self.lower) - 1.0

    def state_and_potential(self, z):
        zs = self._scale(z)
        if self.architecture == "shared":
            out = self.shared_net(zs)
            return out[:, : self.n_state], out[:, self.n_state:]
        return self.state_net(zs), self.potential_net(zs)

    def state(self, z):
        if self.architecture == "shared":
            return self.state_and_potential(z)[0]
        return self.state_net(self._scale(z))

    def potential(self, z):
        return self.state_and_potential(z)[1]

    def forward(self, z):
        return self.state(z)

    @torch.no_grad()
    def predict(self, z, batch_size: int = 65536):
        """Primitive prediction for a ``(N, 1 + d)`` array or tensor, in batches."""
        was_training = self.training
        self.eval()
        dev = self.lower.device
        z = torch.as_tensor(z, dtype=torch.float32)
        outs = [self.state(z[i:i + batch_size].to(dev)).cpu() for i in range(0, len(z), batch_size)]
        if was_training:
            self.train()
        return torch.cat(outs).numpy()


def build_model(problem: ConservationLaw, spec: Dict[str, object]) -> CIPINN:
    spec = dict(spec)
    return CIPINN(
        problem,
        state_hidden=spec.pop("state_hidden"),
        potential_hidden=spec.pop("potential_hidden", None),
        activation=spec.pop("activation", "tanh"),
        architecture=spec.pop("architecture", "two_networks"),
        normalize_inputs=spec.pop("normalize_inputs", True),
        **spec,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
