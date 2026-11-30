"""The five-term CI-PINN objective, Eq. (5).

``L = lam_ibc * L_ibc + lam_phy * L_phy + lam_cpl * L_cpl
      + lam_ent * L_ent + lam_str * L_str``

* ``L_ibc``  initial/boundary mismatch of the state network,
* ``L_phy``  integral-form (physical) loss ``d_t S_{.,j} + F_j(q~) = 0``,
* ``L_cpl``  coupling loss ``div S = q~``,
* ``L_ent``  sampled entropy-inequality violation ``max(0, d_t eta + div phi)^2``,
* ``L_str``  adaptive strong-form loss ``(1 - w) |d_t q~ + div F(q~)|^2`` with
  the compression mask ``w = sigmoid(k ReLU(-div v~))``.

Setting ``lambda_str = 0`` gives ablation setting (iii); additionally setting
``lambda_ent = 0`` gives setting (ii).  ``gate_integral=True`` also multiplies
the integral residual by ``w``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch

from .model import CIPINN
from .problems import ConservationLaw

Tensor = torch.Tensor


@dataclass
class LossWeights:
    lambda_ibc: float = 1.0
    lambda_phy: float = 1.0
    lambda_cpl: float = 1.0
    lambda_ent: float = 1e-2
    lambda_str: float = 1e-2
    mask_k: float = 1.0
    gate_integral: bool = False
    entropy_norm: str = "squared"   # "squared" (Eq. 5) or "abs" (mean absolute violation)

    @property
    def uses_mask(self) -> bool:
        return self.lambda_str > 0 or self.gate_integral

    @classmethod
    def from_dict(cls, d) -> "LossWeights":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown loss options: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self):
        return asdict(self)


def _grad(y: Tensor, z: Tensor) -> Tensor:
    return torch.autograd.grad(y, z, grad_outputs=torch.ones_like(y), create_graph=True,
                               retain_graph=True)[0]


def jacobian_columns(y: Tensor, z: Tensor) -> Tensor:
    """``(N, c) -> (N, c, 1 + d)`` derivatives of each output column."""
    return torch.stack([_grad(y[:, c], z) for c in range(y.shape[1])], dim=1)


def compression_mask(model: CIPINN, problem: ConservationLaw, z: Tensor, k: float) -> Tensor:
    """Shock mask ``w = sigmoid(k ReLU(-div v))`` at ``z``, returned without a graph."""
    z = z.detach().requires_grad_(True)
    w = model.state(z)
    dw = jacobian_columns(w, z)
    return torch.sigmoid(k * torch.relu(problem.compression(w, dw))).detach()


def ci_pinn_loss(model: CIPINN, problem: ConservationLaw, z_f: Tensor, z_b: Tensor, w_b: Tensor,
                 weights: LossWeights, mask: Tensor = None) -> Tuple[Tensor, Dict[str, float]]:
    """Return the total loss and a dictionary of its (unweighted) parts.

    The mask acts as a constant per-point weight: no gradient flows through
    it.  Pass a precomputed ``mask`` (see :func:`compression_mask`) to hold
    it fixed across several evaluations, which L-BFGS line searches need;
    otherwise it is recomputed from the current state network.
    """
    d = problem.spatial_dim
    m = problem.n_conserved
    z_f = z_f.requires_grad_(True)

    w, S = model.state_and_potential(z_f)
    q = problem.to_conserved(w)                    # (N, m)
    F = problem.flux(w)                            # (N, m, d)

    dS = jacobian_columns(S, z_f).view(-1, m, d, 1 + d)   # dS[:, k, j, :] = grad S_{k,j}
    div_S = sum(dS[:, :, j, 1 + j] for j in range(d))     # (N, m)
    R_phy = dS[:, :, :, 0] + F                             # (N, m, d)

    need_state_grad = weights.lambda_ent > 0 or (weights.uses_mask and mask is None)
    dw = jacobian_columns(w, z_f) if need_state_grad else None

    if weights.uses_mask and mask is None:
        mask = torch.sigmoid(weights.mask_k * torch.relu(problem.compression(w, dw))).detach()

    phy_pointwise = (R_phy ** 2).sum(dim=1).mean(dim=1)   # mean over directions, sum over components
    if weights.gate_integral:
        phy_pointwise = mask * phy_pointwise
    L_phy = phy_pointwise.mean()
    L_cpl = ((div_S - q) ** 2).sum(dim=1).mean()

    w_pred_b = model.state(z_b)
    L_ibc = ((w_pred_b - w_b) ** 2).sum(dim=1).mean()

    zero = torch.zeros((), device=z_f.device)
    if weights.lambda_ent > 0:
        viol = torch.relu(problem.entropy_production(w, dw))
        L_ent = (viol ** 2).mean() if weights.entropy_norm == "squared" else viol.mean()
    else:
        L_ent = zero

    if weights.lambda_str > 0:
        dq = jacobian_columns(q, z_f)                                        # (N, m, 1+d)
        divF = sum(jacobian_columns(F[:, :, j], z_f)[:, :, 1 + j] for j in range(d))
        R_str = dq[:, :, 0] + divF
        L_str = ((1.0 - mask) * (R_str ** 2).sum(dim=1)).mean()
    else:
        L_str = zero

    total = (weights.lambda_ibc * L_ibc + weights.lambda_phy * L_phy + weights.lambda_cpl * L_cpl
             + weights.lambda_ent * L_ent + weights.lambda_str * L_str)
    parts = {"total": float(total.detach()), "ibc": float(L_ibc.detach()), "phy": float(L_phy.detach()),
             "cpl": float(L_cpl.detach()), "ent": float(L_ent.detach()), "str": float(L_str.detach())}
    return total, parts
