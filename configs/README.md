# Configurations

Each file is a JSON object that `python -m ci_pinn --config FILE --output RUN_DIR` trains and evaluates.

| File | Purpose |
| --- | --- |
| `burgers.json`, `buckley_leverett.json`, `euler_sod.json`, `euler_lax.json` | Full-size 1D benchmarks (GPU recommended) |
| `euler2d.json`, `swe2d.json` | Full-size 2D benchmarks (large GPU) |
| `cpu_burgers.json`, `cpu_buckley_leverett.json`, `cpu_euler_sod.json` | Smaller 1D runs for a CPU |
| `smoke_burgers.json`, `smoke_euler_sod.json`, `smoke_swe2d.json` | Pipeline checks: training, checkpoint and evaluation |

## Options

```jsonc
{
  "problem":  {"name": "euler1d", "case": "sod"},      // burgers | buckley_leverett | euler1d | euler2d | swe2d, plus parameters
  "model": {
    "architecture": "two_networks",                    // state network + potential network; "shared" = one network, two heads
    "state_hidden": [20, 40, 80, 80, 80, 40, 20],      // hidden widths of the state (primitive) network
    "potential_hidden": [20, 40, 80, 80, 80, 40, 20],  // hidden widths of the potential network (defaults to state_hidden)
    "activation": "tanh",
    "normalize_inputs": true                           // map (t, x[, y]) from the domain box to [-1, 1]
  },
  "loss": {                                            // weights of Eq. (5)
    "lambda_ibc": 1, "lambda_phy": 1, "lambda_cpl": 1, "lambda_ent": 0.01, "lambda_str": 0.01,
    "mask_k": 1.0,                                     // sharpness k of w = sigmoid(k ReLU(-div v))
    "gate_integral": false,                            // also weight the integral residual by w
    "entropy_norm": "squared"                          // "squared" as in Eq. (5), or "abs" (mean absolute violation)
  },
  "sampling": {
    "n_collocation": 50000, "method": "lhs",           // interior points, Latin hypercube
    "n_initial": 340, "n_boundary": 160,               // initial-line and boundary points
    "include_ibc_in_collocation": true
  },
  "stages": [                                          // run in order; "loss" overrides the weights for one stage
    {"optimizer": "adam", "steps": 10000, "lr": 1e-3, "clip_grad_norm": 10.0},
    {"optimizer": "lbfgs", "max_iter": 50000, "history_size": 50, "tolerance_grad": 1e-5,
     "line_search_fn": "strong_wolfe", "repeats": 1}   // the shock mask is refreshed once per repeat
  ],
  "evaluation": {"grid": {"nx": 500}, "contact_variables": ["rho"]},
  "log_every": 200,
  "seed": 0
}
```

## Ablation settings

Copy a configuration and change only the `loss` block:

| Setting | Change |
| --- | --- |
| (ii) IBC + integral + coupling | `"lambda_ent": 0, "lambda_str": 0` |
| (iii) (ii) + entropy | `"lambda_str": 0` |
| (iv) full CI-PINN | both weights positive |
