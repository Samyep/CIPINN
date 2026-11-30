"""Command line: ``python -m ci_pinn --config CONFIG --output RUN_DIR``."""

from __future__ import annotations

import argparse
import json
import sys

import torch

from .training import load_config, train


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ci_pinn", description="Train CI-PINN from a JSON configuration.")
    p.add_argument("--config", required=True, help="path to a configuration file in configs/")
    p.add_argument("--output", required=True, help="new run directory (must not exist or be empty)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None, help="override the configuration seed")
    p.add_argument("--no-eval", action="store_true", help="skip evaluation against the reference")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    summary = train(cfg, args.output, device=args.device, evaluate_after=not args.no_eval)
    json.dump({k: summary[k] for k in ("problem", "train_seconds", "final_loss") if k in summary},
              sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
