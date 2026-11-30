"""Release tests: reference solutions, metric definitions, the CI-PINN loss,
training/checkpoint round trip, and consistency of the transcribed tables."""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ci_pinn import (CIPINN, BuckleyLeverett1D, Burgers1D, Euler1D, Euler2D, LossWeights, ShallowWater2D,
                     ci_pinn_loss, load_checkpoint, train)
from ci_pinn.metrics import errors, regional_errors
from ci_pinn.reference import EulerRiemann, bl_welge_state, fv_solve_2d, swe_dam_break_initial
from ci_pinn.sampling import training_points

ROOT = Path(__file__).resolve().parents[1]
ALL_PROBLEMS = [Burgers1D(), BuckleyLeverett1D(), Euler1D(case="sod"), Euler1D(case="lax"), Euler2D(),
                ShallowWater2D()]


# ---------------------------------------------------------------- references

def test_textbook_sod_star_state():
    # Toro (2009), Table 4.3, test 1
    r = EulerRiemann(left=(1.0, 0.0, 1.0), right=(0.125, 0.0, 0.1))
    assert r.p_star == pytest.approx(0.30313, abs=2e-5)
    assert r.u_star == pytest.approx(0.92745, abs=2e-5)


def test_buckley_leverett_welge_state():
    M = 0.25
    assert bl_welge_state(M) == pytest.approx(np.sqrt(M / (1 + M)), abs=1e-8)


def test_burgers_shock_speed_and_fan():
    p = Burgers1D()
    g = {"t": np.array([0.5]), "x": np.array([-0.3, 0.1, 0.24, 0.26])}
    u, info = p.reference(g)
    assert info.shocks["shock"](0.5) == pytest.approx(0.25)
    np.testing.assert_allclose(u["u"][0], [0.4, 1.0, 1.0, 0.0])


def test_euler_reference_conserves_mass():
    e = Euler1D(case="lax")
    x = np.linspace(-1.0, 2.0, 30001)  # wide enough that no wave leaves the window
    q0 = e.riemann.sample(np.zeros_like(x), x)["rho"]
    q1 = e.riemann.sample(np.full_like(x, 0.18), x)["rho"]
    # mass changes only through the constant boundary fluxes rho*u at the two ends
    flux_in = 0.18 * (e.riemann.left[0] * e.riemann.left[1] - e.riemann.right[0] * e.riemann.right[1])
    assert np.trapezoid(q1 - q0, x) == pytest.approx(flux_in, abs=2e-3)


def test_finite_volume_swe_conserves_mass_before_waves_reach_boundary():
    x = -1 + (np.arange(64) + 0.5) * 2 / 64
    q0 = swe_dam_break_initial(x, x)
    q = fv_solve_2d("swe", q0, dx=2 / 64, t_out=[0.1], g=1.0)
    assert q[-1, 0].sum() == pytest.approx(q0[0].sum(), rel=1e-12)
    assert np.isfinite(q).all() and q[-1, 0].min() > 0.9


# ---------------------------------------------------------------- metrics

def test_metric_definitions_and_ordering():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=1000), rng.normal(size=1000)
    m = errors(a, b, scale=1.0)
    e = np.abs(a - b)
    assert m["L1"] == pytest.approx(e.mean())
    assert m["L2"] == pytest.approx(np.sqrt((e ** 2).mean()))
    assert m["L1"] <= m["L2"] <= m["Linf"]


def test_regional_errors_regions():
    e = Euler1D(case="sod")
    g = e.eval_grid(nt=31, nx=200)
    ref, info = e.reference(g)
    T, X = np.meshgrid(g["t"], g["x"], indexing="ij")
    res = regional_errors(ref, ref, T, X, info, diameter=1.0, contact_variables=("rho",))
    for v in e.state_names:
        assert set(res[v]) == {"Global", "Shock", "Rarefaction"}
        assert res[v]["Global"]["Linf"] == 0.0


def _read(name):
    with open(ROOT / "evaluation" / name, newline="") as fh:
        return list(csv.DictReader(fh))


def test_table2_is_component_mean_of_table_A1():
    acc = collections.defaultdict(list)
    for r in _read("tableA1_euler_components.csv"):
        acc[(r["benchmark"], r["region"], r["metric"], r["method"])].append(float(r["value"]))
    rows = _read("table2_euler_component_average.csv")
    assert len(rows) == 144
    for r in rows:
        vals = acc[(r["benchmark"], r["region"], r["metric"], r["method"])]
        assert len(vals) == 3
        assert np.mean(vals) == pytest.approx(float(r["value"]), abs=0.011)


def test_swe_ablation_setting_iv_matches_table3():
    t3 = {(r["variable"], r["metric"]): float(r["value"]) for r in _read("table3_2d_systems.csv")
          if r["benchmark"] == "SWE 2D" and r["method"] == "CI-PINN"}
    for r in _read("tableA2_ablation.csv"):
        if r["benchmark"] == "SWE 2D" and r["setting"] == "iv":
            assert float(r["value"]) == pytest.approx(t3[(r["variable"], r["metric"])], abs=0.01)


# ---------------------------------------------------------------- loss

class _ConstantState(CIPINN):
    """Exact CI-PINN solution for a constant state: S_{k,j} = q_k x_j / d - F_{k,j} t."""

    def __init__(self, problem, w0):
        super().__init__(problem, [4], architecture="two_networks")
        self.problem = problem
        self.w0 = torch.tensor(w0, dtype=torch.float32)

    def state_and_potential(self, z):
        d = self.problem.spatial_dim
        w = self.w0.expand(len(z), -1) + 0 * z[:, :1]
        q = self.problem.to_conserved(w)            # (N, m)
        F = self.problem.flux(w)                     # (N, m, d)
        S = torch.stack([q[:, k] * (z[:, 1 + j] if j == 0 else 0 * z[:, 1 + j]) - F[:, k, j] * z[:, 0]
                         for k in range(q.shape[1]) for j in range(d)], dim=1)
        return w, S

    def state(self, z):
        return self.state_and_potential(z)[0]


@pytest.mark.parametrize("problem,w0", [
    (Burgers1D(), [0.7]),
    (BuckleyLeverett1D(), [0.3]),
    (Euler1D(case="sod"), [1.2, 0.3, 0.9]),
    (Euler2D(), [1.5, 0.2, -0.4, 1.1]),
    (ShallowWater2D(), [1.3, 0.1, 0.2]),
])
def test_constant_states_have_zero_integral_and_coupling_residuals(problem, w0):
    model = _ConstantState(problem, w0)
    z = torch.rand(64, 1 + problem.spatial_dim)
    weights = LossWeights(lambda_ent=1.0, lambda_str=1.0)
    _, parts = ci_pinn_loss(model, problem, z, z[:4].clone(), model.w0.expand(4, -1).clone(), weights)
    for key in ("phy", "cpl", "ent", "str", "ibc"):
        assert parts[key] == pytest.approx(0.0, abs=1e-10), key


@pytest.mark.parametrize("problem", ALL_PROBLEMS, ids=lambda p: p.name + getattr(p, "case", ""))
def test_loss_is_finite_and_differentiable(problem):
    torch.manual_seed(0)
    model = CIPINN(problem, [8, 8])
    spec = {"n_collocation": 64, "n_initial": 16, "n_boundary": 8}
    z_f, z_b, w_b = (torch.as_tensor(a) for a in training_points(problem, spec, seed=0))
    weights = LossWeights(lambda_ent=0.1, lambda_str=0.1, gate_integral=True)
    loss, parts = ci_pinn_loss(model, problem, z_f, z_b, w_b, weights)
    loss.backward()
    assert np.isfinite(list(parts.values())).all()
    # the potential enters only through its derivatives, so its output bias (a gauge) gets no gradient
    gauge = model.potential_net.net[-1].bias
    for p in model.parameters():
        if p is gauge:
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.abs().sum()) > 0


def test_initial_and_boundary_targets_match_reference():
    for problem in (Burgers1D(), BuckleyLeverett1D(), Euler1D(case="lax")):
        x = np.linspace(problem.lower[1], problem.upper[1], 257)[:, None]
        ref, _ = problem.reference({"t": np.array([0.0]), "x": x[:, 0]})
        w0 = problem.initial_state(x)
        for i, name in enumerate(problem.state_names):
            away = np.ones(len(x), bool)
            for xs in (-0.5, 0.0, 0.5):           # skip points sitting on a jump
                away &= np.abs(x[:, 0] - xs) > 1e-9
            np.testing.assert_allclose(w0[away, i], ref[name][0][away], atol=1e-12)


# ---------------------------------------------------------------- training round trip

def test_train_save_and_reload(tmp_path):
    cfg = json.loads((ROOT / "configs" / "smoke_burgers.json").read_text())
    cfg["sampling"].update(n_collocation=200, n_initial=40, n_boundary=20)
    cfg["stages"] = [{"optimizer": "adam", "steps": 20, "lr": 1e-3},
                     {"optimizer": "lbfgs", "max_iter": 10, "history_size": 5}]
    cfg["evaluation"] = {"grid": {"nt": 20, "nx": 64, "t_start": 0.01}}
    out = tmp_path / "run"
    summary = train(cfg, out, device="cpu", log=lambda s: None)
    for name in ("model.pt", "config.json", "history.json", "summary.json", "prediction.npz"):
        assert (out / name).exists(), name
    assert set(summary["metrics"]["u"]) == {"Global", "Shock", "Rarefaction"}
    problem, model, _ = load_checkpoint(out / "model.pt")
    arrays = np.load(out / "prediction.npz")
    T, X = np.meshgrid(arrays["grid_t"], arrays["grid_x"], indexing="ij")
    again = model.predict(np.stack([T.ravel(), X.ravel()], 1))[:, 0].reshape(T.shape)
    np.testing.assert_allclose(again, arrays["pred_u"], atol=1e-6)
    with pytest.raises(FileExistsError):
        train(cfg, out, device="cpu", log=lambda s: None)


def test_example_checkpoint_loads():
    problem, model, cfg = load_checkpoint(ROOT / "examples" / "weights" / "burgers_smoke.pt")
    assert problem.name == "burgers"
    u = model.predict(np.array([[0.5, -0.3], [0.5, 0.1]]))
    assert np.isfinite(u).all()


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "configs").glob("*.json")))
def test_configs_parse(name):
    from ci_pinn.losses import LossWeights as LW
    from ci_pinn.model import build_model
    from ci_pinn.problems import make_problem
    cfg = json.loads((ROOT / "configs" / name).read_text())
    problem = make_problem(cfg["problem"])
    build_model(problem, cfg["model"])
    LW.from_dict(cfg.get("loss", {}))
    for st in cfg["stages"]:
        LW.from_dict({**cfg.get("loss", {}), **st.get("loss", {})})
        assert st["optimizer"] in ("adam", "lbfgs")
