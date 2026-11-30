# Evaluation data

## Paper tables

These files contain the tables of the paper. All errors are in units of 10⁻³. Lower is better.

| File | Contents |
| --- | --- |
| [Table 1](table1_burgers_buckley_leverett.csv) | Burgers and Buckley–Leverett: 8 methods, 3 regions, 3 metrics |
| [Table 2](table2_euler_component_average.csv) | Sod and Lax shock tubes, averaged over (u, p, ρ) |
| [Table A1](tableA1_euler_components.csv) | The same tubes for each component |
| [Table 3](table3_2d_systems.csv) | 2D Euler Riemann problem and 2D shallow water, CI-PINN against cvPINN, global space–time errors |
| [Table A2](tableA2_ablation.csv) | Loss-component ablation (settings ii, iii, iv) on Buckley–Leverett, 2D SWE and Lax |
| [Table A3](tableA3_cost.csv) | Peak memory and seconds per iteration on one A100, CI-PINN against vanilla PINN |

Rows have the columns `benchmark, variable, region, metric, method, value`; Table A2 has `setting` in place of `method`. The methods are CI-PINN, cvPINN, IPINN, Modified MLP, Causal training, random weight factorization (RWF), adaptive learning rate (Adaptive LR) and vanilla PINN.

## Metric definitions

For a region with N evaluation points and pointwise error eᵢ = |predictionᵢ − referenceᵢ|:

- L1 = (1/N) Σ eᵢ, the mean absolute error
- L2 = ((1/N) Σ eᵢ²)^½, the root-mean-square error
- L∞ = max eᵢ

Each region is averaged over its own points. The 1D regions follow Appendix G:

- the shock neighbourhood is |x − xₛ(t)| ≤ 0.1·diam(Ω); for the Euler tubes, the density's neighbourhood also covers the contact discontinuity;
- the rarefaction region is the fan.

`ci_pinn.metrics.regional_errors` computes all three regions. The training command evaluates every run this way and writes the result to `summary.json`.
