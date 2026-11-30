"""Error metrics and the space-time regions of Appendix G.

All tables in the paper report, for a region with ``N`` evaluation points,

* ``L1  = (1/N) sum |e_i|``          (mean absolute error),
* ``L2  = sqrt((1/N) sum e_i^2)``    (root-mean-square error),
* ``Linf = max |e_i|``,

in units of ``1e-3``.  Because every region is averaged over its own points,
``L1 <= L2 <= Linf`` holds for every entry.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from .reference import WaveInfo

Array = np.ndarray


def errors(pred: Array, ref: Array, mask: Optional[Array] = None, scale: float = 1e3) -> Dict[str, float]:
    """Return ``{"L2", "L1", "Linf"}`` (multiplied by ``scale``) over ``mask``."""
    pred = np.asarray(pred, float)
    ref = np.asarray(ref, float)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: prediction {pred.shape} vs reference {ref.shape}")
    e = np.abs(pred - ref)
    if mask is not None:
        e = e[np.asarray(mask, bool)]
    if e.size == 0:
        return {"L2": float("nan"), "L1": float("nan"), "Linf": float("nan")}
    return {
        "L2": scale * float(np.sqrt(np.mean(e ** 2))),
        "L1": scale * float(np.mean(e)),
        "Linf": scale * float(np.max(e)),
    }


def shock_region(T: Array, X: Array, info: WaveInfo, radius: float,
                 include_contacts: bool = False) -> Array:
    """``|x - x_s(t)| <= radius`` around every shock (and optionally contacts).

    Appendix G uses ``radius = r * diam(Omega)`` with ``r = 0.1``.
    """
    mask = np.zeros(np.broadcast(T, X).shape, bool)
    curves = list(info.shocks.values())
    if include_contacts:
        curves += list(info.contacts.values())
    for xs in curves:
        mask |= np.abs(X - xs(T)) <= radius
    return mask


def rarefaction_region(T: Array, X: Array, info: WaveInfo, pad: float = 0.0) -> Array:
    """Union of the rarefaction fans ``x_left(t) <= x <= x_right(t)``."""
    mask = np.zeros(np.broadcast(T, X).shape, bool)
    for lo, hi in info.fans.values():
        mask |= (X >= lo(T) - pad) & (X <= hi(T) + pad)
    return mask


def regional_errors(pred: Dict[str, Array], ref: Dict[str, Array], T: Array, X: Array,
                    info: WaveInfo, diameter: float, r: float = 0.1,
                    variables: Optional[Iterable[str]] = None,
                    contact_variables: Iterable[str] = ()) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Global / shock / rarefaction errors for each variable (Appendix G).

    The shock neighbourhood is ``|x - x_s(t)| <= r * diameter``.  For the
    variables listed in ``contact_variables`` (density for the Euler tubes)
    the neighbourhood of every contact discontinuity is added.  Regions
    without waves of that kind are left out of the result.
    """
    variables = list(variables or ref.keys())
    contact_variables = set(contact_variables)
    shock_only = shock_region(T, X, info, r * diameter, include_contacts=False)
    with_contacts = shock_region(T, X, info, r * diameter, include_contacts=True)
    raref = rarefaction_region(T, X, info)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for v in variables:
        shock = with_contacts if v in contact_variables else shock_only
        out[v] = {"Global": errors(pred[v], ref[v])}
        if shock.any():        # regions without waves of that kind are left out
            out[v]["Shock"] = errors(pred[v], ref[v], shock)
        if raref.any():
            out[v]["Rarefaction"] = errors(pred[v], ref[v], raref)
    return out
