"""Load a trained CI-PINN checkpoint, evaluate it against the reference, and plot slices.

    python examples/evaluate_checkpoint.py --checkpoint examples/weights/burgers_smoke.pt
    python examples/evaluate_checkpoint.py --checkpoint runs/sod/model.pt --plot sod.png

Prints the Global / Shock / Rarefaction errors (1D, units of 1e-3) or the
global errors (2D) as JSON.  ``--plot`` writes reference-versus-prediction
slices at three times (1D) or snapshots of the first variable (2D).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ci_pinn import evaluate, load_checkpoint


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--plot", default=None, help="optional output image (PNG or PDF)")
    args = p.parse_args(argv)

    problem, model, cfg = load_checkpoint(args.checkpoint, device=args.device)
    metrics, arrays = evaluate(model, problem, cfg.get("evaluation", {}))
    print(json.dumps({"problem": problem.describe(), "metrics_1e-3": metrics}, indent=2))
    if args.plot:
        plot(problem, arrays, args.plot)
        print(f"wrote {args.plot}")


def plot(problem, arrays, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = arrays["grid_t"]
    names = problem.state_names
    if problem.spatial_dim == 1:
        x = arrays["grid_x"]
        idx = [len(t) // 4, len(t) // 2, len(t) - 1]
        fig, axes = plt.subplots(len(names), 3, figsize=(10, 2.6 * len(names)), squeeze=False)
        for r, v in enumerate(names):
            for c, k in enumerate(idx):
                ax = axes[r, c]
                ax.plot(x, arrays[f"ref_{v}"][k], "b-", lw=1.5, label="Reference")
                ax.plot(x, arrays[f"pred_{v}"][k], "g-.", lw=1.5, label="CI-PINN")
                ax.set_title(f"{v}, t = {t[k]:.2f}")
                ax.set_xlabel("x")
        axes[0, 0].legend(frameon=False)
    else:
        v = names[0]
        idx = np.linspace(0, len(t) - 1, min(4, len(t))).astype(int)
        fig, axes = plt.subplots(2, len(idx), figsize=(3 * len(idx), 6), squeeze=False)
        ext = [arrays["grid_x"][0], arrays["grid_x"][-1], arrays["grid_y"][0], arrays["grid_y"][-1]]
        lo, hi = arrays[f"ref_{v}"].min(), arrays[f"ref_{v}"].max()
        for c, k in enumerate(idx):
            for r, (lab, key) in enumerate((("Reference", "ref"), ("CI-PINN", "pred"))):
                axes[r, c].imshow(arrays[f"{key}_{v}"][k].T, origin="lower", extent=ext, vmin=lo, vmax=hi)
                axes[r, c].set_title(f"{lab} {v}, t = {t[k]:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
