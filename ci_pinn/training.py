"""Training and evaluation driver for configuration files.

A configuration is a JSON object with the blocks ``problem``, ``model``,
``loss``, ``sampling``, ``stages``, ``evaluation`` and ``seed``.  See
``configs/README.md`` for every option.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from .losses import LossWeights, ci_pinn_loss, compression_mask
from .metrics import errors, regional_errors
from .model import CIPINN, build_model, count_parameters
from .problems import ConservationLaw, make_problem
from .sampling import training_points

CHECKPOINT_VERSION = 1


def load_config(path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    for key in ("problem", "model", "sampling", "stages"):
        if key not in cfg:
            raise ValueError(f"configuration {path} has no {key!r} block")
    return cfg


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# optimisation
# ---------------------------------------------------------------------------


def _run_stage(model: CIPINN, problem: ConservationLaw, data, weights: LossWeights, stage: Dict[str, Any],
               history: List[Dict[str, Any]], log: Callable[[str], None], log_every: int,
               counter: Dict[str, int]) -> None:
    """Run one optimisation stage.  ``counter["n"]`` counts loss evaluations over all stages."""
    z_f, z_b, w_b = data
    kind = stage["optimizer"]
    name = stage.get("name", kind)
    params = list(model.parameters())
    start = counter["n"]
    last: Dict[str, Any] = {}
    frozen = {"mask": None}   # L-BFGS holds the shock mask fixed within each optimizer.step call

    def record(parts):
        entry = {"evaluation": counter["n"], "stage": name, **parts}
        history.append(entry)
        log(" ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items()))

    def evaluate_loss():
        loss, parts = ci_pinn_loss(model, problem, z_f, z_b, w_b, weights, mask=frozen["mask"])
        counter["n"] += 1
        last.clear()
        last.update(parts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at evaluation {counter['n']}: {parts}")
        if counter["n"] % log_every == 0 or counter["n"] == start + 1:
            record(parts)
        return loss

    if kind == "adam":
        opt = torch.optim.Adam(params, lr=float(stage.get("lr", 1e-3)))
        clip = stage.get("clip_grad_norm")
        for _ in range(int(stage["steps"])):
            opt.zero_grad(set_to_none=True)
            loss = evaluate_loss()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(params, float(clip))
            opt.step()
    elif kind == "lbfgs":
        opt = torch.optim.LBFGS(
            params,
            lr=float(stage.get("lr", 1.0)),
            max_iter=int(stage.get("max_iter", 1000)),
            max_eval=int(stage.get("max_eval", stage.get("max_iter", 1000))),
            history_size=int(stage.get("history_size", 50)),
            tolerance_grad=float(stage.get("tolerance_grad", 1e-5)),
            tolerance_change=float(stage.get("tolerance_change", np.finfo(float).eps)),
            line_search_fn=stage.get("line_search_fn", "strong_wolfe"),
        )

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = evaluate_loss()
            loss.backward()
            return loss

        for _ in range(int(stage.get("repeats", 1))):
            if weights.uses_mask:
                frozen["mask"] = compression_mask(model, problem, z_f, weights.mask_k)
            opt.step(closure)
    else:
        raise ValueError(f"unknown optimizer {kind!r}")
    if last and history and history[-1]["evaluation"] != counter["n"]:
        record(dict(last))
    log(f"stage {name}: {counter['n'] - start} loss evaluations")


def train(cfg: Dict[str, Any], output: Path, device: str = "cpu", log: Optional[Callable[[str], None]] = None,
          evaluate_after: bool = True) -> Dict[str, Any]:
    """Train CI-PINN as described by ``cfg`` and write the run directory ``output``."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} exists and is not empty; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    log = log or print
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    problem = make_problem(cfg["problem"])
    model = build_model(problem, cfg["model"]).to(device)
    base_weights = cfg.get("loss", {})
    z_f, z_b, w_b = training_points(problem, cfg["sampling"], seed)
    data = tuple(torch.as_tensor(a, device=device) for a in (z_f, z_b, w_b))
    log(f"problem={problem.describe()} parameters={count_parameters(model)} "
        f"collocation={len(z_f)} ibc={len(z_b)} device={device}")

    with open(output / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    history: List[Dict[str, Any]] = []
    log_every = int(cfg.get("log_every", 100))
    counter = {"n": 0}
    tic = time.time()
    for i, stage in enumerate(cfg["stages"]):
        weights = LossWeights.from_dict({**base_weights, **stage.get("loss", {})})
        log(f"stage {i}: {stage.get('name', stage['optimizer'])} weights={weights.to_dict()}")
        _run_stage(model, problem, data, weights, stage, history, log, log_every, counter)
    seconds = time.time() - tic

    final_weights = LossWeights.from_dict({**base_weights, **cfg["stages"][-1].get("loss", {})})
    _, final_parts = ci_pinn_loss(model, problem, *data, final_weights)
    save_checkpoint(output / "model.pt", model, problem, cfg)
    with open(output / "history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh)

    summary: Dict[str, Any] = {
        "problem": problem.describe(),
        "parameters": count_parameters(model),
        "train_seconds": seconds,
        "loss_evaluations": counter["n"],
        "final_loss": final_parts,
    }
    if evaluate_after:
        metrics, arrays = evaluate(model, problem, cfg.get("evaluation", {}))
        summary["metrics"] = metrics
        np.savez_compressed(output / "prediction.npz", **arrays)
    with open(output / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    log(f"done in {seconds:.1f}s -> {output}")
    return summary


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def _grid_points(grid: Dict[str, np.ndarray]) -> np.ndarray:
    axes = [grid["t"], grid["x"]] + ([grid["y"]] if "y" in grid else [])
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def evaluate(model: CIPINN, problem: ConservationLaw, spec: Optional[Dict[str, Any]] = None):
    """Errors against the reference on the evaluation grid (units of 1e-3).

    1D problems report Global / Shock / Rarefaction regions (Appendix G);
    2D problems report global space-time errors as in Table 3.
    """
    spec = dict(spec or {})
    grid = problem.eval_grid(**spec.get("grid", {}))
    ref_fields, info = problem.reference(grid)
    shape = tuple(len(grid[k]) for k in (("t", "x", "y") if "y" in grid else ("t", "x")))
    pred_flat = model.predict(_grid_points(grid))
    pred = {name: pred_flat[:, i].reshape(shape) for i, name in enumerate(problem.state_names)}
    if problem.spatial_dim == 1:
        T, X = np.meshgrid(grid["t"], grid["x"], indexing="ij")
        metrics = regional_errors(pred, ref_fields, T, X, info, diameter=problem.diameter,
                                  r=float(spec.get("shock_radius_fraction", 0.1)),
                                  contact_variables=spec.get("contact_variables", ("rho",)))
    else:
        metrics = {v: {"Global": errors(pred[v], ref_fields[v])} for v in problem.state_names}
    arrays = {f"grid_{k}": v for k, v in grid.items()}
    arrays.update({f"pred_{k}": v for k, v in pred.items()})
    arrays.update({f"ref_{k}": v for k, v in ref_fields.items()})
    return metrics, arrays


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------


def save_checkpoint(path, model: CIPINN, problem: ConservationLaw, cfg: Dict[str, Any]) -> None:
    torch.save({
        "version": CHECKPOINT_VERSION,
        "problem": cfg["problem"],
        "model": cfg["model"],
        "config": cfg,
        "state_dict": model.state_dict(),
    }, str(path))


def load_checkpoint(path, device: str = "cpu"):
    """Return ``(problem, model, config)`` from a ``model.pt`` file."""
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    if ckpt.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version {ckpt.get('version')!r}")
    problem = make_problem(ckpt["problem"])
    model = build_model(problem, ckpt["model"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return problem, model, ckpt["config"]
