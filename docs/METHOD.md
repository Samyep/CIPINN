# Method and implementation

This page maps Section 3 of the paper to the `ci_pinn` package.

## The objective in code

`ci_pinn.losses.ci_pinn_loss` evaluates Eq. (5) on collocation points z = (t, x) or (t, x, y):

| Term | Paper | Code |
| --- | --- | --- |
| Initial–boundary | ‖u_IBC − ũ‖² on N_b points | `L_ibc`: squared error summed over primitive components, averaged over points |
| Integral (physical) | (1/(N_f d)) Σ Σ_k ‖∂ₜS̃_k + F_k(q̃)‖² | `L_phy`: averaged over points and the d directions, summed over the m conserved components |
| Coupling | ‖∇·S̃ − q̃‖² | `L_cpl` |
| Entropy | [max(0, ∂ₜη(q̃) + ∇·φ(q̃))]² | `L_ent`, from `problem.entropy_production` |
| Adaptive strong form | (1 − wᵢ) ‖∂ₜq̃ + ∇·F(q̃)‖² | `L_str`, with wᵢ = σ(k ReLU(−∇·ṽ)) |

The potential network has m·d outputs, ordered `S[:, k*d + j]` = S_{k,j}: the potential of conserved variable k in direction j. Only ∂ₜS and ∇·S enter the loss, so the constant offset of S is a gauge. The output bias of the potential network therefore receives no gradient.

The mask is a constant per-point weight: no gradient flows through it. During an L-BFGS stage, the mask is recomputed at the start of each `optimizer.step` call; set `repeats` to refresh it periodically. This keeps the objective consistent with its gradient inside each line search.

## Problem-specific pieces

| Problem | Primitive state | Entropy production (violation if > 0) | Compression −∇·v |
| --- | --- | --- | --- |
| Burgers | u | u (u_t + u u_x)  [η = u²/2] | −u_x |
| Buckley–Leverett | u | u (u_t + f′(u) u_x)  [η = u²/2] | −f″(u) u_x |
| Euler 1D | ρ, u, p | −ρ (s_t + u s_x), s = (ln p − γ ln ρ)/(γ − 1) | −u_x |
| Euler 2D | ρ, u, v, p | −ρ (s_t + u s_x + v s_y) | −(u_x + v_y) |
| Shallow water 2D | h, u, v | ∂ₜη + ∇·φ with η = ½h(u² + v²) + ½gh² | −(u_x + v_y) |

For the scalar laws, v is the characteristic speed f′(u).

## Reference solutions

`ci_pinn/reference.py` needs only NumPy and SciPy:

- **Burgers square wave.** Exact solution: a rarefaction from x = −0.5 and a shock from x = 0.
- **Buckley–Leverett.** Exact solution by the Welge construction.
- **Euler.** Exact Riemann solver (Toro 2009, Chapter 4).
- **2D systems.** Second-order finite volume: minmod-limited MUSCL reconstruction, HLL fluxes, SSP-RK2 and outflow boundaries.
