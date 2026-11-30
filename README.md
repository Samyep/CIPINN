# CI-PINN

**Coupled Integral PINN for Discontinuity** · Yeping Wang and Shihao Yang · NeurIPS 2026 · [arXiv:2411.11276](https://arxiv.org/abs/2411.11276)

Strong-form PINNs struggle with shocks: as a discontinuity sharpens, the pointwise residual grows like 1/ε inside the shock layer. CI-PINN trains a second network for integral potentials S with ∇·S = q, and enforces the conservation law in integral form, ∂ₜS + F(q) = 0. The state is never differentiated across the shock in that constraint. An entropy penalty selects the physical weak solution, and a masked strong-form term refines smooth regions. The method needs no mesh, quadrature or flux reconstruction.

![CI-PINN architecture](figures/figure1_architecture.png)

The objective, Eq. (5) of the paper, combines five terms:

| Term | Enforces |
| --- | --- |
| Initial–boundary | state network ũ matches the initial and boundary data |
| Integral (physical) | ∂ₜS̃ⱼ + Fⱼ(q̃) = 0 for each direction j |
| Coupling | ∇·S̃ = q̃, linking the potential to the state |
| Entropy | max(0, ∂ₜη(q̃) + ∇·φ(q̃))² stays small |
| Adaptive strong form | (1 − w)‖∂ₜq̃ + ∇·F(q̃)‖², where the mask w = σ(k ReLU(−∇·ṽ)) switches it off in compressive regions |

[Method notes](docs/METHOD.md) map each term to the code.

## Paper figures and evaluation data

| Evaluation | Paper coverage | Download |
| --- | --- | --- |
| Scalar laws | Burgers and Buckley–Leverett, 8 methods, Global / Shock / Rarefaction regions | [Table 1](evaluation/table1_burgers_buckley_leverett.csv) |
| Euler shock tubes | Sod and Lax, 8 methods, (u, p, ρ) average and per component | [Table 2](evaluation/table2_euler_component_average.csv), [Table A1](evaluation/tableA1_euler_components.csv) |
| 2D systems | Euler Riemann problem and shallow-water dam break, CI-PINN against cvPINN | [Table 3](evaluation/table3_2d_systems.csv) |
| Ablation and cost | Loss components on BL, 2D SWE and Lax; A100 memory and time per iteration | [Table A2](evaluation/tableA2_ablation.csv), [Table A3](evaluation/tableA3_cost.csv) |

On the four 1D benchmarks, CI-PINN has the lowest global and shock-region L1 and L2 errors in all 16 cells of Tables 1–2, and the lowest rarefaction-region L1 and L2 on both Euler tubes. On the scalar laws, strong-form baselines such as Modified MLP and vanilla PINN are more accurate inside the rarefaction fan. In 2D, CI-PINN improves on cvPINN in all 9 SWE entries and in 9 of 12 Euler entries. [Evaluation notes](evaluation/) define the metrics. [All figures](figures/) includes the appendix comparisons.

![1D benchmarks: Burgers (left) and Euler shock tubes (right)](figures/figure2_1d_benchmarks.png)

![2D benchmarks: shallow-water height (left) and Euler density (right)](figures/figure4_2d_systems.png)

## Run the code

From a checkout, with Python 3.10 or newer:

```bash
python -m pip install -e ".[test,plot]"
python -m pytest -q
python examples/evaluate_checkpoint.py --checkpoint examples/weights/burgers_smoke.pt --plot burgers.png
```

The [example checkpoint](examples/weights/burgers_smoke.pt) is a small Burgers model trained with `configs/smoke_burgers.json`. The evaluation command prints its Global, Shock and Rarefaction errors against the exact solution and plots three time slices.

## Train CI-PINN

Train the Burgers square wave on CPU:

```bash
python -m ci_pinn --config configs/cpu_burgers.json --output runs/burgers --device cpu
```

The run directory contains `model.pt` (the checkpoint), `summary.json` (final losses and errors on the evaluation grid), `history.json`, `prediction.npz` (prediction and reference on the grid) and `config.json`. Choose a new output directory for each run.

| Configuration | Use |
| --- | --- |
| `burgers.json`, `buckley_leverett.json`, `euler_sod.json`, `euler_lax.json` | Full-size 1D benchmarks |
| `euler2d.json`, `swe2d.json` | Full-size 2D benchmarks; need a large GPU |
| `cpu_*.json` | Smaller 1D runs for a CPU |
| `smoke_*.json` | Pipeline checks |

To train on the paper's benchmarks, use the full-size configurations with `--device cuda`. [Configuration notes](configs/README.md) document every option and the loss weights for the ablation settings (ii)–(iv).

## Use a trained model

```python
import numpy as np
from ci_pinn import load_checkpoint

problem, model, config = load_checkpoint("runs/burgers/model.pt", device="cpu")
t = np.full(5, 0.5)
x = np.linspace(-1, 1, 5)
u = model.predict(np.stack([t, x], axis=1))   # columns: problem.state_names
print(problem.state_names, u[:, 0])
```

Inputs are `(t, x)` in 1D and `(t, x, y)` in 2D. The outputs are the primitive variables: `u` for scalar laws, `(rho, u, p)` for 1D Euler, `(rho, u, v, p)` for 2D Euler and `(h, u, v)` for shallow water.

## Use CI-PINN on your own conservation law

[`examples/custom_conservation_law.py`](examples/custom_conservation_law.py) adds the LWR traffic model ρₜ + (ρ(1 − ρ))ₓ = 0 and trains it on CPU. A new law subclasses `ScalarLaw1D`, or `ConservationLaw` for a system, and provides:

| Method | What to return |
| --- | --- |
| `f`, `f_prime`, `f_second` (scalar laws) | the flux and its first two derivatives |
| `to_conserved(w)`, `flux(w)` (systems) | q(w) with shape `(N, m)` and the directional fluxes with shape `(N, m, d)` |
| `entropy_production(w, dw)` | ∂ₜη + ∇·φ for a convex entropy pair; positive values are penalised. `dw` is the Jacobian of `w` with respect to `(t, x[, y])` |
| `compression(w, dw)` | −∇·v, which drives the shock mask |
| `initial_state(x)`, `boundary_state(t, x)` | primitive data on the initial line and the spatial boundary |
| `reference(grid)` (optional) | reference fields for evaluation; skip evaluation with `--no-eval` |

Register the class in `ci_pinn.problems.PROBLEMS` under its `name` so that configurations and checkpoints can refer to it. The class attributes `lower` and `upper` set the space–time box.

## Repository layout

```text
CIPINN/
|-- ci_pinn/          # problems, networks, Eq. (5) loss, training, metrics, exact and FV references
|-- configs/          # full-size, CPU and smoke configurations
|-- examples/         # checkpoint evaluation, a custom conservation law, one example weight
|-- tests/            # tests
|-- evaluation/       # paper tables as CSV
|-- figures/          # paper figures (PNG)
`-- docs/             # method and implementation notes
```

## Citation and licenses

If you use CI-PINN, please cite the paper ([CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{wang2026cipinn,
  title     = {Coupled Integral {PINN} for Discontinuity},
  author    = {Wang, Yeping and Yang, Shihao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

The code is released under the [MIT License](LICENSE). The paper figures are released under [CC BY 4.0](LICENSES/CC-BY-4.0.txt): to reuse or adapt a figure, credit the authors, link to the license and indicate any changes.

This material is based upon work supported by the National Science Foundation under Grant No. DMS-2318883.
