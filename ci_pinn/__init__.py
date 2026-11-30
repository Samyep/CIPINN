"""CI-PINN: Coupled Integral Physics-Informed Neural Networks for discontinuities.

Reference implementation for *Coupled Integral PINN for Discontinuity*
(Yeping Wang and Shihao Yang, NeurIPS 2026).
"""

from .losses import LossWeights, ci_pinn_loss
from .model import CIPINN, MLP, build_model
from .problems import (PROBLEMS, BuckleyLeverett1D, Burgers1D, ConservationLaw, Euler1D, Euler2D, ScalarLaw1D,
                       ShallowWater2D, SystemLaw2D, make_problem)
from .training import evaluate, load_checkpoint, load_config, save_checkpoint, train

__version__ = "1.0.0"

__all__ = [
    "CIPINN", "MLP", "build_model", "LossWeights", "ci_pinn_loss", "PROBLEMS", "ConservationLaw",
    "ScalarLaw1D", "SystemLaw2D",
    "Burgers1D", "BuckleyLeverett1D", "Euler1D", "Euler2D", "ShallowWater2D", "make_problem",
    "train", "evaluate", "load_checkpoint", "save_checkpoint", "load_config", "__version__",
]
