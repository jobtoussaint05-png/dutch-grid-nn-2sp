"""
Overnight experiment runner (does NOT change any existing pipeline file - it re-uses the modules).

Experiments
-----------
  A  "current" sampling   : LHS, x = ub * u**1.5 * s,  s ~ logUniform(0.01, 1)      (your DataGenConfig defaults)
  B  "margin"  sampling   : LHS in a broad box [0, hi] around the full-model optimum (MARGIN_CENTER below)
                            + the embedded model is solved twice: on the full box [0, ub] AND on the sampling box
                            (a trust region - the NN is only asked for plans it has seen data around)
  F  iterative refinement : solve embedded -> evaluate true cost at x_emb -> add x_emb + perturbations to the
                            training data -> retrain -> re-solve   (several rounds)

  S  scenario experiment : NN only (no MILPs), trained on 120 scenarios x 4000 plans, scored on the UNSEEN
                            extremity scenario sets (same eval sets as A/B -> directly comparable with 12 scenarios).
                            Writes to its own folder (results_night_scen120), so the A/B/F results are never touched.
                            Run:  python night_experiments.py --only S      (test first: --quick --only S)
                            Compare with the 12-scenario runs:
                                  python night_plots.py --compare results_night results_night_scen120

  A and B run for every value in NightConfig.n_samples_list (interleaved: A(n), B(n), A(next n), ...), so if the
  night ends early you still have complete A-vs-B comparisons for the smaller n.

Every run records (besides everything main.py measures):
  * NN error AT the full-model optimum x* and AT the embedded solution x_emb  (is the NN accurate where it matters?)
  * whether the surrogate itself prefers x_emb over x*     (model error)  or not  (solver did not finish)
  * distance x_emb <-> x*, installed MW per technology, best plan in the training data, coverage of x* by the data
  * out-of-sample true cost of x* and x_emb on every extremity scenario set

Output (everything is saved, crash-safe, resumable):
  <results_dir>/runs/<run>/   result.json, data.npz (X, Q, Qhat), model.pt, history.csv, plans.csv,
                               extremity_eval.csv, oos.csv, training/parity/residual plots
  <results_dir>/*.csv         aggregated tables (rebuilt after every run)
  <results_dir>/plots/...     one graph per measurement comparing all experiments (rebuilt after every run)
  <results_dir>/log.txt       full console log

Usage (from the project root, same place you run main.py):
  python night_experiments.py --quick          # tiny settings, ~minutes: check that EVERYTHING works first
  python night_experiments.py                  # the real overnight run
  python night_experiments.py --only A,B       # subset of experiments
  python night_experiments.py --force          # recompute runs that already have a result.json
  python night_plots.py results_night          # re-make all graphs from the saved results
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from copy import deepcopy
from dataclasses import dataclass, field, replace, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from config import ExperimentConfig
from utils import config_hash, ensure_dir
from scenarios.generator import ScenarioGenerator
from optimization.model_data import (build_grid_params, ScenarioInputs, grid_fingerprint, GridParams,
                                     R, I, TECHS, REGIONS)
from optimization.data_generation import get_dataset, solve_second_stage_table
from optimization.full_model import solve_full_model
from optimization.embedded_model import solve_embedded_model
from ml.dataset import make_split
from ml.train import train_network, predict_table
from analysis.metrics import evaluate_tables
from analysis import plots as base_plots

# ---------------------------------------------------------------------------------------------------------------
# Full-model optimum you gave (column "full"), in grid.x_names() order. Used as the centre of the margin sampling.
MARGIN_CENTER: Dict[str, float] = {
    "X_North_wind": 0, "X_North_solar": 0, "X_North_gas": 9, "X_North_coal": 0, "X_North_nuclear": 1,
    "X_East_wind": 0, "X_East_solar": 877038, "X_East_gas": 16, "X_East_coal": 0, "X_East_nuclear": 1,
    "X_South_wind": 0, "X_South_solar": 52242614, "X_South_gas": 0, "X_South_coal": 0, "X_South_nuclear": 1,
    "X_West_wind": 5244, "X_West_solar": 0, "X_West_gas": 0, "X_West_coal": 0, "X_West_nuclear": 1,
    "XS_North": 500, "XS_East": 500, "XS_South": 500, "XS_West": 500,
}


# ===============================================================================================================
#                                              SETTINGS  (edit here)
# ===============================================================================================================
@dataclass
class NightConfig:
    results_dir: str = "results_night"
    cache_dir: str = os.path.join("results", "cache")   # shared with main.py -> already generated data is re-used
    experiments: List[str] = field(default_factory=lambda: ["A", "B", "F"])

    # --- A / B: number of training plans
    n_samples_list: List[int] = field(default_factory=lambda: [250, 500, 1000, 2000, 4000])
    train_extremities: List[float] = field(default_factory=lambda: [1.0])   # extremity of the TRAINING scenarios
    nn_seeds: List[int] = field(default_factory=lambda: [0])                 # >1 seed -> mean + min/max band in plots

    # --- "current" sampling (A)
    current_method: str = "lhs"
    current_power: float = 1.5
    current_scale_min: float = 0.01

    # --- "margin" sampling (B):  hi_j = min(ub_j, max(factor * x*_j + abs, zero_frac * ub_j)),  lo_j = 0
    #     zero_frac = 0.5  ->  "enough of this technology to cover the region's peak demand on its own"
    #     (the ub's are 2x that), i.e. the rational range for a variable that is 0 at the optimum.
    margin_factor: float = 2.0                 # 9 gas units -> 2*9+2 = 20  (your example)
    margin_abs: float = 2.0
    margin_zero_frac: float = 0.5
    margin_zero_prob: float = 0.3              # P(variable exactly 0) for variables that are 0 at the optimum
    margin_cap_at_ub: bool = True              # the embedded/full models can never go above ub anyway
    box_embedding: bool = True                 # B: also solve the embedded model restricted to the sampling box

    # --- embedded MILP time limit (the expensive part: your last run hit 3h with an 83% gap)
    emb_time_limit: float = 1200.0             # seconds per embedded solve
    emb_mip_gap: float = 1e-3

    # --- F: iterative refinement
    refine_sampling: str = "current"
    refine_n: int = 1000
    refine_rounds: int = 3                     # number of re-trainings after the initial solve
    refine_perturb: int = 30                   # extra plans around x_emb per round (+ x_emb itself)
    refine_sigma: float = 0.3                  # multiplicative noise  x * exp(N(0, sigma))
    refine_zero_flip: float = 0.1              # P(a zero variable gets a small positive value)

    # --- S: more training scenarios (NN accuracy only, no full / embedded model)
    scen_results_dir: str = "results_night_scen120"
    scen_n_scenarios: int = 120
    scen_n_samples: List[int] = field(default_factory=lambda: [4000])
    scen_samplings: List[str] = field(default_factory=lambda: ["current", "margin"])

    verbose_nn: bool = False


def quick_overrides(base: ExperimentConfig, night: NightConfig):
    """Tiny settings to check the whole night run end-to-end in a few minutes. Same code path, same outputs."""
    night.results_dir = "results_night_quick"
    night.cache_dir = os.path.join("results_night_quick", "cache")
    night.n_samples_list = [16, 32]
    night.emb_time_limit = 30.0
    night.refine_n, night.refine_rounds, night.refine_perturb = 16, 2, 4
    night.scen_results_dir, night.scen_n_scenarios, night.scen_n_samples = "results_night_scen120_quick", 6, [16]
    base.scenario.n_scenarios, base.scenario.n_days, base.scenario.debug_horizon_hours = 3, 1, 6
    base.nn.hidden_layers, base.nn.nodes_per_layer, base.nn.epochs = 2, 8, 30
    base.evalcfg.extremities, base.evalcfg.n_scenarios, base.evalcfg.n_samples = [2.0], 3, 8


# ===============================================================================================================
#                                                 helpers
# ===============================================================================================================
class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8"); self.out = sys.stdout
    def write(self, s):
        self.out.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.out.flush(); self.f.flush()


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def center_vector(grid: GridParams) -> np.ndarray:
    names = grid.x_names()
    missing = [n for n in names if n not in MARGIN_CENTER]
    if missing:
        raise KeyError(f"MARGIN_CENTER misses {missing}")
    return np.array([max(0.0, float(MARGIN_CENTER[n])) for n in names])


def margin_box(grid: GridParams, night: NightConfig) -> np.ndarray:
    ub = grid.x_upper()
    c = center_vector(grid)
    hi = np.maximum(night.margin_factor * c + night.margin_abs, night.margin_zero_frac * ub)
    if night.margin_cap_at_ub:
        hi = np.minimum(hi, ub)
    hi[: R * I] = np.ceil(hi[: R * I])
    return hi


def sample_margin(grid: GridParams, night: NightConfig, n: int, seed: int) -> np.ndarray:
    hi = margin_box(grid, night)
    c = center_vector(grid)
    u = qmc.LatinHypercube(d=len(hi), seed=seed).random(n)
    x = hi[None, :] * u
    rng = np.random.default_rng(seed + 20_000)
    zero_vars = np.where(c == 0)[0]
    x[:, zero_vars] *= (rng.random((n, len(zero_vars))) >= night.margin_zero_prob)
    x[:, : R * I] = np.rint(x[:, : R * I])
    return x


def true_q_table(grid, sc, X, solver_cfg) -> np.ndarray:
    """Exact second-stage cost Q[p, n] for a few plans (parallel over scenarios)."""
    return solve_second_stage_table(grid, sc, np.atleast_2d(np.asarray(X, float)), solver_cfg)


def capacity_mw(grid: GridParams, x: np.ndarray) -> Dict[str, float]:
    X, XS = grid.split_x(np.asarray(x, float))
    out = {f"cap_{t}_mw": float((X[:, i] * grid.unit_mw[i]).sum()) for i, t in enumerate(TECHS)}
    out["cap_storage_mwh"] = float(XS.sum())
    return out


# ===============================================================================================================
#                          context per training-scenario extremity (shared by all runs)
# ===============================================================================================================
class Context:
    def __init__(self, base: ExperimentConfig, night: NightConfig, train_ext: float,
                 n_scenarios: Optional[int] = None, solve_full: bool = True):
        self.base, self.night = base, night
        self.sc_cfg = deepcopy(base.scenario); self.sc_cfg.extremity = train_ext
        if n_scenarios is not None:
            self.sc_cfg.n_scenarios = n_scenarios
        self.cache_dir = ensure_dir(night.cache_dir)
        self.gen = ScenarioGenerator(self.sc_cfg, self.cache_dir)
        self.train_set = self.gen.generate()
        self.grid = build_grid_params(base.grid, self.sc_cfg.n_days, self.sc_cfg.horizon)
        self.sc = ScenarioInputs(self.train_set.raw, self.grid, self.sc_cfg.variables)
        self.ub = self.grid.x_upper()
        self.box = margin_box(self.grid, night)
        self._eval_sc: Dict[float, ScenarioInputs] = {}
        self._eval_data: Dict[tuple, dict] = {}
        self._oos_cache: Dict[tuple, np.ndarray] = {}
        if solve_full:
            self.full = self._full_model()
        else:      # S: no extensive form (would be 10x larger); use the known optimum x* as reference plan
            self.full = {"x": center_vector(self.grid), "objective": float("nan")}
        self.full_q_train = self.true_q(self.full["x"], self.sc)       # exact Q(x*, w) on training scenarios

    # ------------------------------------------------------------------ full model (solved once, cached on disk)
    def _full_model(self) -> dict:
        key = config_hash(self.sc_cfg, {"grid": grid_fingerprint(self.grid), "gap": self.base.solver.mip_gap})
        path = os.path.join(self.cache_dir, f"night_full_{key}.json")
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            d["x"] = np.array(d["x"]); log(f"full model loaded from cache (obj {d['objective']:.4e})")
            return d
        log("solving full extensive-form model ...")
        full = solve_full_model(self.grid, self.sc, self.base.solver)
        if full.get("x") is None:
            raise RuntimeError(f"full model returned no solution (status {full['status']})")
        with open(path, "w") as f:
            json.dump(full, f, default=jsonable, indent=1)
        log(f"full model: obj {full['objective']:.4e} in {full['solve_time']:.1f}s")
        c = center_vector(self.grid)
        dev = np.abs(full["x"] - c) / np.maximum(self.ub, 1)
        if dev.max() > 0.05:
            log("WARNING: this full-model optimum differs from MARGIN_CENTER (max rel. dev "
                f"{dev.max():.2f} of ub) - the margin box is built around MARGIN_CENTER, as configured.")
        return full

    # ------------------------------------------------------------------ helpers
    def true_q(self, x, sc: ScenarioInputs) -> np.ndarray:
        return true_q_table(self.grid, sc, x, self.base.solver)[0]

    def eval_extremities(self) -> List[float]:
        return sorted(set(self.base.evalcfg.extremities) | {self.sc_cfg.extremity})

    def eval_sc(self, e: float) -> ScenarioInputs:
        if e not in self._eval_sc:
            ev = self.base.evalcfg
            es = self.gen.generate(n_scenarios=ev.n_scenarios, extremity=e, seed=ev.seed)
            self._eval_sc[e] = ScenarioInputs(es.raw, self.grid, self.sc_cfg.variables)
        return self._eval_sc[e]

    def oos_q(self, x: np.ndarray, e: float) -> np.ndarray:
        k = (tuple(np.round(x, 6)), e)
        if k not in self._oos_cache:
            self._oos_cache[k] = self.true_q(x, self.eval_sc(e))
        return self._oos_cache[k]

    # ------------------------------------------------------------------ datasets
    def dataset(self, sampling: str, n: int, seed: int, label: str, sc: ScenarioInputs, sc_cfg) -> dict:
        nt = self.night
        if sampling == "current":
            dg = deepcopy(self.base.datagen)
            dg.sampling_method, dg.sampling_power, dg.sampling_scale_min = nt.current_method, nt.current_power, nt.current_scale_min
            return get_dataset(self.grid, sc, sc_cfg, dg, self.base.solver, n, seed, self.cache_dir, label)
        if sampling == "margin":
            key = config_hash(sc_cfg, {"n": n, "seed": seed, "box": self.box.tolist(), "zp": nt.margin_zero_prob,
                                       "c": center_vector(self.grid).tolist(), "grid": grid_fingerprint(self.grid),
                                       "gap": self.base.solver.stage2_mip_gap, "tl": self.base.solver.stage2_time_limit,
                                       "label": label})
            path = os.path.join(self.cache_dir, f"data_{label}margin_{key}.npz")
            if os.path.exists(path):
                z = np.load(path)
                log(f"[data] loaded cached margin {label} dataset ({z['X'].shape[0]} plans)")
                return {"X": z["X"], "Q": z["Q"], "solve_time": float(z["solve_time"])}
            X = sample_margin(self.grid, nt, n, seed)
            t0 = time.perf_counter()
            Q = solve_second_stage_table(self.grid, sc, X, self.base.solver)
            dt = time.perf_counter() - t0
            log(f"[data] margin {label}: solved {Q.size} second-stage problems in {dt:.1f}s")
            np.savez_compressed(path, X=X, Q=Q, solve_time=dt)
            return {"X": X, "Q": Q, "solve_time": dt}
        raise ValueError(f"unknown sampling '{sampling}'")

    def eval_dataset(self, sampling: str, e: float) -> dict:
        k = (sampling, e)
        if k not in self._eval_data:
            ev = self.base.evalcfg
            ecfg = deepcopy(self.sc_cfg); ecfg.extremity = e; ecfg.n_scenarios = ev.n_scenarios; ecfg.seed = ev.seed
            self._eval_data[k] = self.dataset(sampling, ev.n_samples, ev.seed, "eval", self.eval_sc(e), ecfg)
        return self._eval_data[k]


# ===============================================================================================================
#                                           one NN + decision analysis
# ===============================================================================================================
def train_nn(ctx: Context, X, Q, seed: int):
    cfg = deepcopy(ctx.base.nn); cfg.seed = seed
    XI = ctx.sc.features(cfg.scenario_features)
    split = make_split(X, Q, XI, ctx.ub, cfg)
    model, hist = train_network(split, cfg, ctx.night.verbose_nn)
    return cfg, XI, split, model, hist


def nn_pred_op(ctx: Context, model, split, XI, x) -> float:
    return float(predict_table(model, split.scalers, np.atleast_2d(x), XI).mean())


def solve_and_analyse(ctx: Context, model, split, XI, nn_cfg, box: Optional[np.ndarray], variant: str) -> dict:
    """Embedded model (optionally on a restricted box) + all decision diagnostics."""
    nt, g = ctx.night, ctx.grid
    solver = deepcopy(ctx.base.solver); solver.time_limit = nt.emb_time_limit; solver.mip_gap = nt.emb_mip_gap
    grid_e = g if box is None else replace(g, x_ub=box[: R * I].reshape(R, I).astype(float), xs_ub=box[R * I:].astype(float))
    log(f"   embedded model [{variant}] (time limit {solver.time_limit:.0f}s) ...")
    emb = solve_embedded_model(grid_e, ctx.sc, model, split.scalers, nn_cfg.scenario_features, solver, ctx.base.embed)
    d = {"variant": variant, "solve_time": emb["solve_time"], "build_time": emb["build_time"], "status": emb["status"],
         "n_binaries": emb["n_binaries"], "n_vars": emb["n_vars"], "n_constrs": emb["n_constrs"],
         "surrogate_objective": emb["surrogate_objective"], "mip_gap": emb.get("mip_gap", np.nan)}
    full = ctx.full
    d["full_objective"], d["full_solve_time"] = full["objective"], full["solve_time"]
    if emb.get("x") is None:
        log(f"   [{variant}] no solution found"); return d | {"x": None}
    x = emb["x"]
    q_true = ctx.true_q(x, ctx.sc)
    inv = g.invest_cost(x)
    pred = nn_pred_op(ctx, model, split, XI, x)
    pred_full = nn_pred_op(ctx, model, split, XI, full["x"])
    true_full = float(np.mean(ctx.full_q_train))
    surr_full = g.invest_cost(full["x"]) + pred_full
    d.update({
        "investment_cost": inv, "true_op_cost": float(np.mean(q_true)), "true_objective": inv + float(np.mean(q_true)),
        "regret_pct": 100 * (inv + np.mean(q_true) - full["objective"]) / full["objective"],
        "nn_pred_op_cost": pred, "nn_err_at_x_pct": 100 * (pred - np.mean(q_true)) / max(abs(np.mean(q_true)), 1.0),
        "surrogate_obj_at_xfull": surr_full,
        "surrogate_prefers_emb": float(emb["surrogate_objective"] <= surr_full + 1e-6 * abs(surr_full)),
        "surrogate_gap_vs_xfull_pct": 100 * (emb["surrogate_objective"] - surr_full) / abs(surr_full),
        "x_dist_norm_l1": float(np.mean(np.abs(x - full["x"]) / np.maximum(ctx.ub, 1))),
        "n_vars_differ": int(np.sum(np.abs(x - full["x"]) > 1e-6 * np.maximum(ctx.ub, 1))),
        "speedup_solve": full["solve_time"] / max(emb["solve_time"], 1e-9),
        "true_op_at_xfull": true_full,
    })
    d.update({f"emb_{k}": v for k, v in capacity_mw(g, x).items()})
    d.update({f"full_{k}": v for k, v in capacity_mw(g, full["x"]).items()})
    log(f"   [{variant}] regret {d['regret_pct']:.2f}%  NN err at x_emb {d['nn_err_at_x_pct']:.1f}%  "
        f"gap {d['mip_gap']:.3f}  {d['solve_time']:.0f}s")
    d["x"] = x
    return d


def oos_rows(ctx: Context, plans: List[tuple]) -> List[dict]:
    """True cost of each (variant, x) on every extremity scenario set; all plans solved in one parallel batch."""
    g, xf = ctx.grid, ctx.full["x"]
    plans = [(v, x) for v, x in plans if x is not None] + [("full model", xf)]
    rows = []
    for e in ctx.eval_extremities():
        todo = [x for _, x in plans if (tuple(np.round(x, 6)), e) not in ctx._oos_cache]
        if todo:
            Qt = true_q_table(g, ctx.eval_sc(e), np.vstack(todo), ctx.base.solver)
            for x, q in zip(todo, Qt):
                ctx._oos_cache[(tuple(np.round(x, 6)), e)] = q
        cf = g.invest_cost(xf) + np.nanmean(ctx.oos_q(xf, e))
        for v, x in plans:
            c = g.invest_cost(x) + np.nanmean(ctx.oos_q(x, e))
            rows.append({"variant": v, "extremity": e, "true_cost": c, "full_true_cost": cf,
                         "regret_vs_full_pct": 100 * (c - cf) / cf})
    return rows


# ===============================================================================================================
#                                               A / B : one run
# ===============================================================================================================
def run_one(ctx: Context, sampling: str, n: int, seed: int, out_dir: str, decisions: bool = True) -> dict:
    base, g = ctx.base, ctx.grid
    t_run = time.perf_counter()
    info = {"run": os.path.basename(out_dir), "sampling": sampling, "n_samples": n, "nn_seed": seed,
            "train_extremity": ctx.sc_cfg.extremity, "n_scenarios": ctx.sc.N, "n_days": ctx.sc_cfg.n_days}

    # ---- data
    data = ctx.dataset(sampling, n, base.datagen.seed, "train", ctx.sc, ctx.sc_cfg)
    X, Q = data["X"], data["Q"]
    nn_row = dict(info, datagen_time_s=data["solve_time"], n_nan_q=int(np.isnan(Q).sum()))

    # ---- data coverage of the optimum
    xf = ctx.full["x"]
    plan_obj = np.array([g.invest_cost(x) for x in X]) + np.nanmean(Q, axis=1)
    nn_row.update({
        "best_sampled_plan_regret_pct": 100 * (np.nanmin(plan_obj) - ctx.full["objective"]) / ctx.full["objective"],
        "dist_xfull_to_nearest_plan": float(np.min(np.mean(np.abs(X - xf) / np.maximum(ctx.ub, 1), axis=1))),
        "median_plan_true_cost": float(np.nanmedian(plan_obj)),
    })

    # ---- NN
    log(f"   training NN on {len(X)} plans x {ctx.sc.N} scenarios ...")
    nn_cfg, XI, split, model, hist = train_nn(ctx, X, Q, seed)
    Qhat = predict_table(model, split.scalers, X, XI)
    nn_row.update({"nn_train_time_s": hist["train_time"], "epochs_run": len(hist["train"]),
                   "best_val_loss": float(np.min(hist["val"]))})
    for part in ("train", "test"):
        nn_row.update(evaluate_tables(Q, Qhat, split.plans[part], prefix=f"{part}_"))
    pred_full = nn_pred_op(ctx, model, split, XI, xf)
    nn_row["nn_err_at_xfull_pct"] = 100 * (pred_full - np.mean(ctx.full_q_train)) / np.mean(ctx.full_q_train)
    log(f"   NN test rel-MAE (expected Q) {nn_row['test_exp_rel_mae_pct']:.3f}%   NN error at x* {nn_row['nn_err_at_xfull_pct']:.2f}%")

    s_te, n_te = split.idx["test"]
    base_plots.training_curve(hist, os.path.join(out_dir, "training_curve.png"))
    base_plots.parity_plot(Q[s_te, n_te], Qhat[s_te, n_te], os.path.join(out_dir, "parity_test.png"))
    base_plots.residual_hist(Q[s_te, n_te], Qhat[s_te, n_te], os.path.join(out_dir, "residuals_test.png"))
    pd.DataFrame({"train": hist["train"], "val": hist["val"], "lr": hist["lr"]}).to_csv(os.path.join(out_dir, "history.csv"), index_label="epoch")
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    np.savez_compressed(os.path.join(out_dir, "data.npz"), X=X, Q=Q, Qhat=Qhat, test_plans=split.plans["test"])

    # ---- robustness: NN on other extremities
    ext_rows = []
    for e in ctx.eval_extremities():
        ed = ctx.eval_dataset(sampling, e)
        eq = predict_table(model, split.scalers, ed["X"], ctx.eval_sc(e).features(nn_cfg.scenario_features))
        m = evaluate_tables(ed["Q"], eq, prefix=""); m["extremity"] = e
        q_true = ctx.oos_q(xf, e)                                         # exact Q(x*, w) on the UNSEEN scenarios
        q_pred = predict_table(model, split.scalers, xf[None, :], ctx.eval_sc(e).features(nn_cfg.scenario_features))[0]
        m["nn_err_at_xstar_pct"] = 100 * (q_pred.mean() - q_true.mean()) / q_true.mean()
        m["nn_scen_rel_mae_at_xstar_pct"] = 100 * np.mean(np.abs(q_pred - q_true)) / np.mean(np.abs(q_true))
        ext_rows.append(dict(info, **m))
    pd.DataFrame(ext_rows).to_csv(os.path.join(out_dir, "extremity_eval.csv"), index=False)

    # ---- decisions
    if not decisions:
        nn_row["run_time_s"] = time.perf_counter() - t_run
        res = {"nn": nn_row, "decisions": [], "extremity": ext_rows, "oos": [], "config": base.to_dict(),
               "night": asdict(ctx.night)}
        with open(os.path.join(out_dir, "result.json"), "w") as f:
            json.dump(res, f, indent=1, default=jsonable)
        return res
    dec_rows, sols, plans = [], [], {"var": g.x_names(), "ub": ctx.ub, "margin_box_hi": ctx.box, "full": xf}
    variants = [("full box", None)]
    if sampling == "margin" and ctx.night.box_embedding:
        variants.append(("sampling box", ctx.box))
    for vname, box in variants:
        try:
            d = solve_and_analyse(ctx, model, split, XI, nn_cfg, box, vname)
        except Exception as ex:
            log(f"   [{vname}] FAILED: {ex}"); traceback.print_exc()
            d = {"variant": vname, "error": str(ex), "x": None}
        x = d.pop("x")
        plans[f"emb {vname}"] = x if x is not None else np.full(len(xf), np.nan)
        dec_rows.append(dict(info, **d))
        sols.append((vname, x))
    log("   out-of-sample evaluation on the extremity scenario sets ...")
    oos = [dict(info, **r) for r in oos_rows(ctx, sols)]
    pd.DataFrame(plans).to_csv(os.path.join(out_dir, "plans.csv"), index=False)
    pd.DataFrame(oos).to_csv(os.path.join(out_dir, "oos.csv"), index=False)

    nn_row["run_time_s"] = time.perf_counter() - t_run
    res = {"nn": nn_row, "decisions": dec_rows, "extremity": ext_rows, "oos": oos,
           "plans": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in plans.items()},
           "config": base.to_dict(), "night": asdict(ctx.night)}
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=jsonable)
    return res


# ===============================================================================================================
#                                         F : iterative refinement
# ===============================================================================================================
def perturb(ctx: Context, x: np.ndarray, k: int, rng) -> np.ndarray:
    nt, ub = ctx.night, ctx.ub
    P = x[None, :] * np.exp(rng.normal(0.0, nt.refine_sigma, size=(k, len(x))))
    zero = (x[None, :] == 0) & (rng.random((k, len(x))) < nt.refine_zero_flip)
    P = np.where(zero, rng.random((k, len(x))) * 0.1 * ub[None, :], P)
    P = np.clip(P, 0, ub[None, :])
    P[:, : R * I] = np.rint(P[:, : R * I])
    return P


def run_refinement(ctx: Context, out_dir: str) -> List[dict]:
    nt, base = ctx.night, ctx.base
    path = os.path.join(out_dir, "result.json")
    rows: List[dict] = []
    if os.path.exists(path):
        with open(path) as f:
            rows = json.load(f)["rounds"]
    data = ctx.dataset(nt.refine_sampling, nt.refine_n, base.datagen.seed, "train", ctx.sc, ctx.sc_cfg)
    X, Q = data["X"].copy(), data["Q"].copy()
    aug_path = os.path.join(out_dir, "augmented_data.npz")
    if rows and os.path.exists(aug_path):
        z = np.load(aug_path); X, Q = z["X"], z["Q"]
    rng = np.random.default_rng(123 + len(rows))
    for k in range(len(rows), nt.refine_rounds + 1):
        log(f"   refinement round {k}: {len(X)} plans")
        nn_cfg, XI, split, model, hist = train_nn(ctx, X, Q, nt.nn_seeds[0])
        Qhat = predict_table(model, split.scalers, X, XI)
        m = evaluate_tables(Q, Qhat, split.plans["test"], prefix="test_")
        d = solve_and_analyse(ctx, model, split, XI, nn_cfg, None, "full box")
        x = d.pop("x")
        row = {"round": k, "n_plans": len(X), **m, **d}
        rows.append(row)
        with open(path, "w") as f:
            json.dump({"rounds": rows, "night": asdict(nt)}, f, indent=1, default=jsonable)
        if x is None or k == nt.refine_rounds:
            break
        new = np.vstack([x[None, :], perturb(ctx, x, nt.refine_perturb, rng)])
        log(f"   solving stage 2 for {len(new)} new plans around x_emb ...")
        Qn = true_q_table(ctx.grid, ctx.sc, new, base.solver)
        X, Q = np.vstack([X, new]), np.vstack([Q, Qn])
        np.savez_compressed(aug_path, X=X, Q=Q)
    return rows


# ===============================================================================================================
#                                          aggregation + main loop
# ===============================================================================================================
def aggregate(results_dir: str):
    runs_dir = os.path.join(results_dir, "runs")
    nn, dec, ext, oos, ref = [], [], [], [], []
    for name in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        p = os.path.join(runs_dir, name, "result.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            r = json.load(f)
        if "rounds" in r:
            ref += [dict(run=name, **x) for x in r["rounds"]]
        else:
            nn.append(r["nn"]); dec += r["decisions"]; ext += r["extremity"]; oos += r["oos"]
    for rows, fn in ((nn, "nn_results"), (dec, "decision_results"), (ext, "nn_extremity"),
                     (oos, "oos_extremity"), (ref, "refinement")):
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(results_dir, f"{fn}.csv"), index=False)


def make_plots(results_dir: str):
    try:
        import night_plots
        night_plots.make_all(results_dir)
    except Exception as ex:
        log(f"plotting failed (results are saved, re-run: python night_plots.py {results_dir}): {ex}")
        traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny settings to test the full run in minutes")
    ap.add_argument("--only", type=str, default=None, help="comma separated subset of A,B,F,S")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have results")
    args = ap.parse_args()

    base, night = ExperimentConfig(), NightConfig()
    if args.quick:
        quick_overrides(base, night)
    if args.only:
        night.experiments = [s.strip().upper() for s in args.only.split(",")]
    if night.experiments == ["S"]:
        return run_scenario_experiment(base, night, args)
    ensure_dir(night.results_dir)
    sys.stdout = Tee(os.path.join(night.results_dir, "log.txt"))
    sys.stderr = sys.stdout

    samplings = [s for s, e in (("current", "A"), ("margin", "B")) if e in night.experiments]
    runs = [(te, n, s, seed) for te in night.train_extremities for n in night.n_samples_list
            for s in samplings for seed in night.nn_seeds]
    n_emb = sum(1 + (s == "margin" and night.box_embedding) for _, _, s, _ in runs)
    n_emb += (night.refine_rounds + 1) * len(night.train_extremities) if "F" in night.experiments else 0
    log(f"=== night run {'(QUICK) ' if args.quick else ''}-> {night.results_dir} ===")
    log(f"{len(runs)} A/B runs, {n_emb} embedded solves; worst case for the MILPs alone "
        f"{n_emb * night.emb_time_limit / 3600:.1f} h (+ data generation, training, evaluation)")

    t0 = time.perf_counter()
    for te in night.train_extremities:
        try:
            ctx = Context(base, night, te)
        except Exception as ex:
            log(f"context for train extremity {te} FAILED: {ex}"); traceback.print_exc(); continue
        pd.DataFrame({"var": ctx.grid.x_names(), "ub": ctx.ub, "center": center_vector(ctx.grid),
                      "margin_box_hi": ctx.box}).to_csv(os.path.join(night.results_dir, "margin_box.csv"), index=False)
        for (te_, n, s, seed) in [r for r in runs if r[0] == te]:
            name = f"{s}_ext{te}_n{n}_seed{seed}"
            out = ensure_dir(os.path.join(night.results_dir, "runs", name))
            if os.path.exists(os.path.join(out, "result.json")) and not args.force:
                log(f"skip {name} (done)"); continue
            log(f"######## {name}  (elapsed {(time.perf_counter() - t0) / 60:.0f} min)")
            try:
                run_one(ctx, s, n, seed, out)
            except Exception as ex:
                log(f"RUN {name} FAILED: {ex}"); traceback.print_exc()
            aggregate(night.results_dir); make_plots(night.results_dir)
        if "F" in night.experiments:
            name = f"refine_{night.refine_sampling}_ext{te}_n{night.refine_n}"
            out = ensure_dir(os.path.join(night.results_dir, "runs", name))
            if args.force and os.path.exists(os.path.join(out, "result.json")):
                os.remove(os.path.join(out, "result.json"))
            log(f"######## {name}")
            try:
                run_refinement(ctx, out)
            except Exception as ex:
                log(f"REFINEMENT FAILED: {ex}"); traceback.print_exc()
            aggregate(night.results_dir); make_plots(night.results_dir)
    log(f"=== done in {(time.perf_counter() - t0) / 3600:.2f} h ===")


def run_scenario_experiment(base: ExperimentConfig, night: NightConfig, args):
    """S: NN trained on many scenarios, scored on unseen extremity scenario sets. Own results folder."""
    rd = ensure_dir(night.scen_results_dir)
    sys.stdout = Tee(os.path.join(rd, "log.txt")); sys.stderr = sys.stdout
    t0 = time.perf_counter()
    log(f"=== scenario experiment: {night.scen_n_scenarios} training scenarios -> {rd} ===")
    for te in night.train_extremities:
        ctx = Context(base, night, te, n_scenarios=night.scen_n_scenarios, solve_full=False)
        for n in night.scen_n_samples:
            for s in night.scen_samplings:
                for seed in night.nn_seeds:
                    name = f"{s}_ext{te}_n{n}_scen{night.scen_n_scenarios}_seed{seed}"
                    out = ensure_dir(os.path.join(rd, "runs", name))
                    if os.path.exists(os.path.join(out, "result.json")) and not args.force:
                        log(f"skip {name} (done)"); continue
                    log(f"######## {name}  (elapsed {(time.perf_counter() - t0) / 60:.0f} min)")
                    try:
                        run_one(ctx, s, n, seed, out, decisions=False)
                    except Exception as ex:
                        log(f"RUN {name} FAILED: {ex}"); traceback.print_exc()
                    aggregate(rd); make_plots(rd)
    log(f"=== done in {(time.perf_counter() - t0) / 3600:.2f} h ===")


if __name__ == "__main__":          # guard required on Windows (multiprocessing uses 'spawn')
    main()
