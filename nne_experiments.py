"""
NN-E experiments for the thesis - everything in ONE run, crash-safe and resumable.

Idea: the network never sees long scenarios. Every scenario (of any length) is cut into consecutive 2-day
WINDOWS. NN-E is trained to predict the mean cost of a window SET; a T-hour problem with N scenarios is
"N * T/48 windows", and its expected operating cost is approximated by (T/48) * NN-E(x, all its windows).
The final plans are always evaluated with the EXACT second stage over the full horizon.

Blocks (run in this order; choose with --only):
  V  window validation   exact long-horizon cost vs. sum of its 2-day windows (justifies the decomposition)
  D  data size           3 sampling methods x training sizes  -> accuracy + decisions vs. the full model
  N  neurons             3 sampling methods x widths of Phi_E (binaries) at the largest size
  G  generalisation      the 3 largest networks on UNSEEN windows: number of scenarios K x extremity
  T  timing              full model for growing (scenarios, days) until > 5 min, fit, extrapolate to the large
                         plan; embedded model on all these sizes AND on the large plan (+ exact evaluation)

Sampling methods:
  uniform      Latin hypercube in [0, ub]   (ub = the deliberately high upper bounds)
  margin_lp    margin box around the LP relaxation of a SMALL extensive form (few scenarios / days)
  margin_full  margin box around the optimum of the full model of the decision problem

Usage (project root):
  python nne_experiments.py --quick            # tiny version of EVERYTHING (minutes) - run this first
  python nne_experiments.py                    # the real run
  python nne_experiments.py --only V,D         # subset of blocks
  python nne_experiments.py --force            # recompute finished units
  python nne_plots.py results_nne              # (re)make all figures
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from copy import deepcopy
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from config import ExperimentConfig
from utils import config_hash, ensure_dir
from scenarios.generator import ScenarioGenerator
from optimization.model_data import R, I, TECHS
from optimization.data_generation import solve_second_stage_table
from optimization.nne_core import (make_grid, gen_raw, cut_windows, inputs, sample_uniform, sample_margin,
                                   margin_box, draw_window_lists, solve_sparse, solve_extensive,
                                   solve_embedded_nne, true_cost)
from ml.nne import (NNEArch, NNETrainCfg, SparseData, train_nne, predict_plan_sets, fingerprint,
                    predict_fixed_set, regression_metrics)

SAMPLINGS = ["uniform", "margin_lp", "margin_full"]


# =====================================================================================================
#                                          SETTINGS (edit here)
# =====================================================================================================
@dataclass
class NNEExpConfig:
    results_dir: str = "results_nne"
    experiments: List[str] = field(default_factory=lambda: ["V", "D", "N", "G", "T"])
    window_hours: int = 48                      # the 2-day window the network is trained on

    # ---- training window pool: long scenarios cut into windows (same shape as the decision scenarios)
    pool_long: int = 60                         # 60 x 30 days -> 900 windows (5 per month and region of the year)
    pool_long_hours: int = 720
    pool_seed: int = 101

    # ---- samples (one sample = one random plan + its own random list of windows)
    n_samples: int = 4000                       # training samples per sampling method
    n_test: int = 400                           # extra held-out plans per method (accuracy)
    k_min: int = 8                              # windows per sample ~ U{k_min..k_max}
    k_max: int = 64
    big_frac: float = 0.05                      # this share of the samples gets k_big windows (large sets)
    k_big: int = 256
    train_sizes: List[int] = field(default_factory=lambda: [100, 500, 2000, 4000])
    sample_seed: int = 1

    # ---- margin box: hi = min(ub, max(factor*c + add, zero_frac*ub)); zeros of c are 0 with prob zero_prob
    margin_factor: float = 2.0
    margin_add: float = 2.0
    margin_zero_frac: float = 0.5
    margin_zero_prob: float = 0.3
    margin_bound_prob: float = 0.0              # >0: variables at their bound in c are put at the bound w.p. this

    # ---- LP-relaxation centre: small extensive form, ALL integers relaxed
    lp_scenarios: int = 6
    lp_hours: int = 48
    lp_seed: int = 55

    # ---- decision problem: full model must be solvable here (gives x* for regret)
    dec_scenarios: int = 12
    dec_hours: int = 96                         # 4 days = 2 windows per scenario
    dec_seed: int = 202

    # ---- network + training
    arch: NNEArch = field(default_factory=NNEArch)
    train: NNETrainCfg = field(default_factory=NNETrainCfg)
    widths: List[int] = field(default_factory=lambda: [8, 16, 32, 64])   # neurons per Phi_E layer (block N)

    # ---- generalisation (block G)
    gen_extremities: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0])
    gen_long: int = 20                          # unseen long scenarios per extremity -> windows
    gen_windows: int = 256                      # windows kept per extremity
    gen_K: List[int] = field(default_factory=lambda: [8, 32, 128, 256])  # set sizes tested
    gen_reps: int = 5                           # random subsets per K
    gen_plans: int = 40                         # random test plans (+ x*, LP centre, the surrogate plans)
    gen_seed: int = 303
    gen_reoptimize: bool = True                 # also re-optimise with the unseen set and evaluate exactly
    gen_reopt_K: int = 128

    # ---- window validation (block V)
    val_plans: int = 10
    val_long: int = 5
    val_seed: int = 404

    # ---- timing (block T)
    timing_hours: List[int] = field(default_factory=lambda: [48, 96, 192, 336, 720])
    timing_scenarios: List[int] = field(default_factory=lambda: [6, 12, 24, 48, 96, 240])
    timing_threshold: float = 300.0             # stop growing once the full model needs more than this (s)
    timing_limit: float = 900.0                 # time limit of a single full-model timing solve
    timing_max_vars: float = 3e6                # skip sizes whose extensive form would exceed this (memory)
    timing_seed: int = 505
    timing_method: str = "margin_full"          # network used for the embedded timings
    large_scenarios: int = 240
    large_hours: int = 720
    large_eval: bool = True                     # exact evaluation of the plans on the large scenario set

    # ---- solver
    full_time_limit: float = 3600.0
    emb_time_limit: float = 300.0
    emb_gap: float = 1e-3
    long_eval_time_limit: float = 120.0         # stage-2 time limit for long-horizon exact evaluations

    def base_name(self, method: str) -> str:
        return f"{method}_n{max(self.train_sizes)}_w{self.arch.phi_hidden[0]}"


def quick_overrides(c: NNEExpConfig, base: ExperimentConfig):
    """Tiny settings: SAME code path, fits a size-limited Gurobi licence, finishes in minutes."""
    c.results_dir = "results_nne_quick"
    c.window_hours = 4
    c.pool_long, c.pool_long_hours = 6, 16
    c.n_samples, c.n_test, c.k_min, c.k_max, c.big_frac, c.k_big = 30, 10, 2, 6, 0.1, 12
    c.train_sizes = [10, 30]
    c.lp_scenarios, c.lp_hours = 2, 4
    c.dec_scenarios, c.dec_hours = 2, 8
    c.arch = NNEArch(enc_hidden=32, d1=16, d2=8, phi_hidden=[16, 16])
    c.train = NNETrainCfg(epochs=15, patience=5, k_min=2, k_cap=12, batch_size=16, min_steps_per_epoch=5)
    c.widths = [8, 16]
    c.gen_extremities, c.gen_long, c.gen_windows, c.gen_K, c.gen_reps = [1.0, 2.0], 3, 12, [2, 6, 12], 2
    c.gen_plans, c.gen_reopt_K = 5, 6
    c.val_plans, c.val_long = 3, 2
    c.timing_hours, c.timing_scenarios, c.timing_threshold, c.timing_limit = [4, 8], [1, 2, 3], 1.0, 5.0
    c.large_scenarios, c.large_hours = 4, 16
    c.full_time_limit, c.emb_time_limit, c.long_eval_time_limit = 60.0, 20.0, 20.0


# =====================================================================================================
#                                                helpers
# =====================================================================================================
class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8"); self.out = sys.__stdout__
    def write(self, s):
        self.out.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.out.flush(); self.f.flush()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.bool_): return bool(o)
    return str(o)


def save_unit(path, table: str, rows: List[dict], extra: dict | None = None):
    with open(path, "w") as f:
        json.dump({"table": table, "rows": rows, **(extra or {})}, f, indent=1, default=jsonable)


def capacity(grid, x) -> Dict[str, float]:
    X, XS = grid.split_x(np.asarray(x, float))
    out = {f"cap_{t}_mw": float((X[:, i] * grid.unit_mw[i]).sum()) for i, t in enumerate(TECHS)}
    out["cap_storage_mwh"] = float(XS.sum())
    return out


# =====================================================================================================
#                                    context: scenarios, centres, data
# =====================================================================================================
class Ctx:
    def __init__(self, c: NNEExpConfig, base: ExperimentConfig, force: bool):
        self.c, self.base, self.force = c, base, force
        self.rd = ensure_dir(c.results_dir)
        self.runs = ensure_dir(os.path.join(c.results_dir, "runs"))
        self.cache = ensure_dir(os.path.join(c.results_dir, "cache"))
        self.vars = base.scenario.variables
        s = base.solver
        self.s2 = s                                                     # data generation (stage 2)
        self.s_full = replace(s, time_limit=c.full_time_limit)
        self.s_emb = replace(s, time_limit=c.emb_time_limit, mip_gap=c.emb_gap)
        self.s_long = replace(s, stage2_time_limit=c.long_eval_time_limit)
        self.gen = ScenarioGenerator(deepcopy(base.scenario), os.path.join("results", "cache"))
        self.wh = c.window_hours
        for h in [c.dec_hours, c.pool_long_hours, c.large_hours] + list(c.timing_hours):
            if h % self.wh:
                raise ValueError(f"horizon {h} h is not a multiple of the window length {self.wh} h")
        self.grid_w = make_grid(base.grid, self.wh)
        self.ub = self.grid_w.x_upper()

        log("generating scenario pools ...")
        self.pool = inputs(cut_windows(gen_raw(self.gen, c.pool_long, c.pool_long_hours, 1.0, c.pool_seed), self.wh),
                           self.grid_w, self.vars)
        self.F_pool = self.pool.features("raw")
        raw_dec = gen_raw(self.gen, c.dec_scenarios, c.dec_hours, 1.0, c.dec_seed)
        self.grid_dec = make_grid(base.grid, c.dec_hours)
        self.dec = inputs(raw_dec, self.grid_dec, self.vars)
        self.dec_w = inputs(cut_windows(raw_dec, self.wh), self.grid_w, self.vars)
        self.F_dec = self.dec_w.features("raw")
        self.nw_dec = c.dec_hours / self.wh
        log(f"pool: {self.pool.N} windows of {self.wh} h | decision problem: {c.dec_scenarios} x {c.dec_hours} h "
            f"= {self.dec_w.N} windows")
        self._centres()
        self.data: Dict[str, dict] = {}

    # ------------------------------------------------------------------ x* (full model) and LP centre
    def _centres(self):
        c = self.c
        key = config_hash(self.base.grid, self.base.scenario,
                          {k: getattr(c, k) for k in ("dec_scenarios", "dec_hours", "dec_seed", "lp_scenarios",
                                                      "lp_hours", "lp_seed", "window_hours", "full_time_limit")})
        path = os.path.join(self.cache, f"centres_{key}.json")
        if os.path.exists(path) and not self.force:
            with open(path) as f:
                d = json.load(f)
            log("centres loaded from cache")
        else:
            log(f"full model (decision problem {c.dec_scenarios} x {c.dec_hours} h) ...")
            full = solve_extensive(self.grid_dec, self.dec, self.s_full)
            if full.get("x") is None:
                raise RuntimeError(f"full model gave no solution: {full}")
            log(f"   objective {full['objective']:.4e}, {full['solve_time']:.1f} s, gap {full['mip_gap']:.2e}, "
                f"{full['n_vars']:,} variables")
            log(f"LP relaxation ({c.lp_scenarios} x {c.lp_hours} h) ...")
            grid_lp = make_grid(self.base.grid, c.lp_hours)
            sc_lp = inputs(gen_raw(self.gen, c.lp_scenarios, c.lp_hours, 1.0, c.lp_seed), grid_lp, self.vars)
            lp = solve_extensive(grid_lp, sc_lp, self.s_full, relax=True)
            if lp.get("x") is None:
                raise RuntimeError(f"LP relaxation gave no solution: {lp}")
            log(f"   LP objective {lp['objective']:.4e}, {lp['solve_time']:.1f} s")
            x_lp_int = np.array(lp["x"]); x_lp_int[: R * I] = np.rint(x_lp_int[: R * I])
            # exact costs of x* and of the (rounded) LP centre on the decision problem, and window costs of x*
            tot, op, _ = true_cost(self.grid_dec, self.dec, np.vstack([full["x"], x_lp_int]), self.s_long)
            _, opw, Qw = true_cost(self.grid_w, self.dec_w, np.array(full["x"])[None], self.s2)
            d = {"full": {k: v for k, v in full.items()}, "lp": {k: v for k, v in lp.items()},
                 "x_star": full["x"], "x_lp": lp["x"], "x_lp_int": x_lp_int,
                 "true_cost_xstar": float(tot[0]), "true_cost_xlp": float(tot[1]),
                 "window_cost_xstar": float(opw[0])}
            with open(path, "w") as f:
                json.dump(d, f, indent=1, default=jsonable)
        self.full, self.lp = d["full"], d["lp"]
        self.x_star, self.x_lp = np.array(d["x_star"], float), np.array(d["x_lp_int"], float)
        self.cost_xstar, self.cost_xlp = d["true_cost_xstar"], d["true_cost_xlp"]
        self.wcost_xstar = d["window_cost_xstar"]
        pd.DataFrame({"var": self.grid_w.x_names(), "ub": self.ub, "x_star": self.x_star, "x_lp": np.array(d["x_lp"]),
                      "box_margin_lp": margin_box(self.grid_w, np.array(d["x_lp"]), c.margin_factor, c.margin_add, c.margin_zero_frac),
                      "box_margin_full": margin_box(self.grid_w, self.x_star, c.margin_factor, c.margin_add, c.margin_zero_frac)}
                     ).to_csv(os.path.join(self.rd, "centre_plans.csv"), index=False)
        save_unit(os.path.join(self.runs, "centres.json"), "centres", [{
            "full_objective": self.full["objective"], "full_solve_time": self.full["solve_time"],
            "full_gap": self.full["mip_gap"], "full_n_vars": self.full["n_vars"], "lp_objective": self.lp["objective"],
            "lp_solve_time": self.lp["solve_time"], "true_cost_xstar": self.cost_xstar, "true_cost_xlp": self.cost_xlp,
            "lp_centre_regret_pct": 100 * (self.cost_xlp - self.cost_xstar) / self.cost_xstar,
            **{f"xstar_{k}": v for k, v in capacity(self.grid_w, self.x_star).items()},
            **{f"xlp_{k}": v for k, v in capacity(self.grid_w, self.x_lp).items()}}])

    # ------------------------------------------------------------------ data per sampling method
    def dataset(self, method: str) -> dict:
        if method in self.data:
            return self.data[method]
        c = self.c
        n = c.n_samples + c.n_test
        seed = c.sample_seed + SAMPLINGS.index(method)
        centre = {"uniform": None, "margin_lp": np.array(self.lp["x"], float), "margin_full": self.x_star}[method]
        key = config_hash(self.base.grid, self.base.scenario, {"m": method, "n": n, "seed": seed,
                          "pool": [c.pool_long, c.pool_long_hours, c.pool_seed, self.wh],
                          "k": [c.k_min, c.k_max, c.big_frac, c.k_big],
                          "box": [c.margin_factor, c.margin_add, c.margin_zero_frac, c.margin_zero_prob, c.margin_bound_prob],
                          "centre": None if centre is None else np.round(centre, 4).tolist(),
                          "s2": [self.s2.stage2_mip_gap, self.s2.stage2_time_limit]})
        path = os.path.join(self.cache, f"data_{method}_{key}.npz")
        if os.path.exists(path) and not self.force:
            z = np.load(path)
            d = {k: z[k] for k in ("X", "W", "Q", "lens")}
            d["time"] = float(z["time"])
            log(f"[data] {method}: loaded ({len(d['X'])} plans, {int(d['lens'].sum()):,} solves)")
        else:
            if method == "uniform":
                X = sample_uniform(self.grid_w, n, seed)
            else:
                X = sample_margin(self.grid_w, centre, n, seed, c.margin_factor, c.margin_add, c.margin_zero_frac,
                                  c.margin_zero_prob, c.margin_bound_prob)
            lists = draw_window_lists(n, self.pool.N, seed + 7, c.k_min, c.k_max, c.big_frac, c.k_big)
            log(f"[data] {method}: solving {sum(map(len, lists)):,} second-stage problems ({n} plans) ...")
            t0 = time.perf_counter()
            W, Q, lens = solve_sparse(self.grid_w, self.pool, X, lists, self.s2)
            dt = time.perf_counter() - t0
            log(f"[data] {method}: done in {dt / 60:.1f} min ({int(np.isnan(Q[W >= 0]).sum())} failed solves)")
            np.savez_compressed(path, X=X, W=W, Q=Q, lens=lens, time=dt)
            d = {"X": X, "W": W, "Q": Q, "lens": lens, "time": dt}
        sd = SparseData(d["X"], d["W"], d["Q"], d["lens"])
        d["train"] = sd.subset(np.arange(c.n_samples))
        d["test"] = sd.subset(np.arange(c.n_samples, n))
        d["n_solves"] = int(d["lens"].sum())
        self.data[method] = d
        return d


# =====================================================================================================
#                                   one network: train + accuracy + decision
# =====================================================================================================
def run_network(ctx: Ctx, method: str, n: int, width: int, block: str) -> dict:
    c = ctx.c
    name = f"{method}_n{n}_w{width}"
    out = ensure_dir(os.path.join(ctx.runs, name))
    rpath = os.path.join(out, "result.json")
    if os.path.exists(rpath) and not ctx.force:
        log(f"skip {name} (done)")
        with open(rpath) as f:
            return json.load(f)
    log(f"######## {name}  [{block}]")
    d = ctx.dataset(method)
    arch = replace(c.arch, phi_hidden=[width] * len(c.arch.phi_hidden))
    train = d["train"].subset(np.arange(min(n, len(d["train"].X))))
    model, sc, hist = train_nne(train, ctx.F_pool, ctx.ub, arch, c.train)
    torch.save({"state": model.state_dict(), "arch": asdict(arch), "scalers": asdict(sc)}, os.path.join(out, "model.pt"))
    pd.DataFrame({"train": hist["train"], "val": hist["val"]}).to_csv(os.path.join(out, "history.csv"), index_label="epoch")
    info = {"run": name, "sampling": method, "n_samples": n, "width": width, "block": block,
            "n_phi_neurons": int(sum(arch.phi_hidden)), "train_time_s": hist["train_time"],
            "epochs_run": hist["epochs_run"], "best_val_loss": hist["best_val"],
            "datagen_time_s": d["time"] * float(d["lens"][:n].sum()) / max(float(d["lens"].sum()), 1.0),
            "datagen_solves": int(d["lens"][:n].sum())}

    # ---- accuracy: own test plans and the common (uniform) test plans
    acc = dict(info)
    p, t = predict_plan_sets(model, d["test"], ctx.F_pool, sc)
    acc.update(regression_metrics(p, t, "test_"))
    du = ctx.dataset("uniform")
    p, t = predict_plan_sets(model, du["test"], ctx.F_pool, sc)
    acc.update(regression_metrics(p, t, "testU_"))
    lam = fingerprint(model, ctx.F_dec, sc)
    pred_xstar = float(predict_fixed_set(model, ctx.x_star, lam, sc)[0])
    acc["err_at_xstar_pct"] = 100 * (pred_xstar - ctx.wcost_xstar) / ctx.wcost_xstar
    log(f"   test rel-MAE {acc['test_rel_mae_pct']:.2f}% (uniform test {acc['testU_rel_mae_pct']:.2f}%), "
        f"error at x* {acc['err_at_xstar_pct']:+.2f}%")

    # ---- decision on the decision problem
    dec = dict(info)
    log(f"   embedded model (limit {c.emb_time_limit:.0f} s) ...")
    emb = solve_embedded_nne(ctx.grid_dec, ctx.nw_dec, model, sc, lam, ctx.s_emb)
    dec.update({k: emb[k] for k in ("solve_time", "build_time", "status", "n_vars", "n_binaries", "n_constrs",
                                    "surrogate_objective", "mip_gap")})
    x = emb.get("x")
    if x is not None:
        tot, _, _ = true_cost(ctx.grid_dec, ctx.dec, x[None], ctx.s_long)
        _, opw, _ = true_cost(ctx.grid_w, ctx.dec_w, x[None], ctx.s2)
        pred_x = float(predict_fixed_set(model, x, lam, sc)[0])
        surr_star = ctx.grid_dec.invest_cost(ctx.x_star) + ctx.nw_dec * pred_xstar
        dec.update({
            "true_cost": float(tot[0]), "true_cost_xstar": ctx.cost_xstar,
            "regret_pct": 100 * (tot[0] - ctx.cost_xstar) / ctx.cost_xstar,
            "nn_err_at_x_pct": 100 * (pred_x - opw[0]) / opw[0],
            "err_at_xstar_pct": acc["err_at_xstar_pct"],
            "surrogate_prefers_emb": float(emb["surrogate_objective"] <= surr_star * (1 + 1e-9)),
            "x_dist_norm_l1": float(np.mean(np.abs(x - ctx.x_star) / np.maximum(ctx.ub, 1))),
            "n_vars_differ": int(np.sum(np.abs(x - ctx.x_star) > 1e-6 * np.maximum(ctx.ub, 1))),
            "speedup_vs_full": ctx.full["solve_time"] / max(emb["solve_time"], 1e-9),
            "full_solve_time": ctx.full["solve_time"],
            **{f"emb_{k}": v for k, v in capacity(ctx.grid_w, x).items()},
            **{f"full_{k}": v for k, v in capacity(ctx.grid_w, ctx.x_star).items()}})
        log(f"   regret {dec['regret_pct']:.2f}%  NN error at x_emb {dec['nn_err_at_x_pct']:+.1f}%  "
            f"{emb['solve_time']:.0f} s, gap {emb['mip_gap']:.3f}, {emb['n_binaries']} binaries")
    res = {"table": "network", "accuracy": acc, "decision": dec,
           "x_emb": None if x is None else x.tolist(), "x_names": ctx.grid_w.x_names()}
    with open(rpath, "w") as f:
        json.dump(res, f, indent=1, default=jsonable)
    return res


def load_network(ctx: Ctx, name: str):
    ck = torch.load(os.path.join(ctx.runs, name, "model.pt"), weights_only=False)
    from ml.nne import NNE, NNEScalers
    arch = NNEArch(**ck["arch"])
    model = NNE(len(ctx.ub), ctx.F_pool.shape[1], arch)
    model.load_state_dict(ck["state"]); model.eval()
    s = ck["scalers"]
    sc = NNEScalers(np.array(s["x_scale"]), np.array(s["f_mean"]), np.array(s["f_std"]), s["y_mean"], s["y_std"])
    with open(os.path.join(ctx.runs, name, "result.json")) as f:
        res = json.load(f)
    return model, sc, res


# =====================================================================================================
#                                                  blocks
# =====================================================================================================
def block_V(ctx: Ctx):
    c = ctx.c
    path = os.path.join(ctx.runs, "window_validation.json")
    if os.path.exists(path) and not ctx.force:
        log("skip V (done)"); return
    log(f"######## V: exact {c.large_hours} h cost vs sum of {c.large_hours // ctx.wh} windows")
    Xv = np.vstack([sample_uniform(ctx.grid_w, c.val_plans, c.val_seed), ctx.x_star, ctx.x_lp])
    labels = [f"uniform_{i}" for i in range(c.val_plans)] + ["x_star", "x_lp"]
    raw = gen_raw(ctx.gen, c.val_long, c.large_hours, 1.0, c.val_seed)
    grid_l = make_grid(ctx.base.grid, c.large_hours)
    t0 = time.perf_counter()
    Q_exact = solve_second_stage_table(grid_l, inputs(raw, grid_l, ctx.vars), Xv, ctx.s_long)
    t_exact = time.perf_counter() - t0
    nw = c.large_hours // ctx.wh
    t0 = time.perf_counter()
    Q_w = solve_second_stage_table(ctx.grid_w, inputs(cut_windows(raw, ctx.wh), ctx.grid_w, ctx.vars), Xv, ctx.s2)
    t_win = time.perf_counter() - t0
    Q_sum = Q_w.reshape(len(Xv), c.val_long, nw).sum(2)
    rows = []
    for p in range(len(Xv)):
        for s in range(c.val_long):
            rows.append({"plan": labels[p], "scenario": s, "exact": Q_exact[p, s], "windows_sum": Q_sum[p, s],
                         "rel_diff_pct": 100 * (Q_sum[p, s] - Q_exact[p, s]) / Q_exact[p, s]})
    df = pd.DataFrame(rows)
    log(f"   windows - exact: mean {df.rel_diff_pct.mean():+.2f}%, mean |.| {df.rel_diff_pct.abs().mean():.2f}%, "
        f"max |.| {df.rel_diff_pct.abs().max():.2f}%  (exact {t_exact:.0f} s, windows {t_win:.0f} s)")
    save_unit(path, "window_validation", rows, {"time_exact_s": t_exact, "time_windows_s": t_win})


def block_D(ctx: Ctx):
    for n in ctx.c.train_sizes:
        for m in SAMPLINGS:
            try:
                run_network(ctx, m, n, ctx.c.arch.phi_hidden[0], "D")
            except Exception as e:
                log(f"RUN {m} n={n} FAILED: {e}"); traceback.print_exc()
            aggregate(ctx.rd)


def block_N(ctx: Ctx):
    n = max(ctx.c.train_sizes)
    for w in ctx.c.widths:
        for m in SAMPLINGS:
            try:
                run_network(ctx, m, n, w, "N")
            except Exception as e:
                log(f"RUN {m} w={w} FAILED: {e}"); traceback.print_exc()
            aggregate(ctx.rd)


def block_G(ctx: Ctx):
    c = ctx.c
    nets = {}
    for m in SAMPLINGS:
        name = c.base_name(m)
        if not os.path.exists(os.path.join(ctx.runs, name, "result.json")):
            run_network(ctx, m, max(c.train_sizes), c.arch.phi_hidden[0], "D")
        nets[m] = load_network(ctx, name)
    plans = [sample_uniform(ctx.grid_w, c.gen_plans, c.gen_seed), ctx.x_star[None], ctx.x_lp[None]]
    labels = [f"uniform_{i}" for i in range(c.gen_plans)] + ["x_star", "x_lp"]
    for m, (_, _, res) in nets.items():
        if res.get("x_emb") is not None:
            plans.append(np.array(res["x_emb"])[None]); labels.append(f"x_emb_{m}")
    P = np.vstack(plans)
    for ei, ext in enumerate(c.gen_extremities):
        path = os.path.join(ctx.runs, f"generalisation_ext{ext}.json")
        if os.path.exists(path) and not ctx.force:
            log(f"skip G ext={ext} (done)"); continue
        log(f"######## G: unseen windows, extremity {ext}")
        raw = cut_windows(gen_raw(ctx.gen, c.gen_long, c.pool_long_hours, ext, c.gen_seed + 17 * ei + 1), ctx.wh)
        rng = np.random.default_rng(c.gen_seed + ei)
        raw = raw[rng.choice(len(raw), size=min(c.gen_windows, len(raw)), replace=False)]
        scg = inputs(raw, ctx.grid_w, ctx.vars)
        Fg = scg.features("raw")
        Qg = solve_second_stage_table(ctx.grid_w, scg, P, ctx.s2)                 # [plans, windows]
        inv = np.array([ctx.grid_w.invest_cost(x) for x in P])
        rows_acc, rows_dec = [], []
        for m, (model, sc, res) in nets.items():
            for K in [k for k in c.gen_K if k <= scg.N]:
                reps = []
                for r in range(c.gen_reps):
                    sub = rng.choice(scg.N, size=K, replace=False)
                    lam = fingerprint(model, Fg[sub], sc)
                    pred = predict_fixed_set(model, P, lam, sc)
                    true = np.nanmean(Qg[:, sub], axis=1)
                    met = regression_metrics(pred[:c.gen_plans], true[:c.gen_plans])     # random test plans only
                    for lab in ("x_star", "x_lp", f"x_emb_{m}"):
                        if lab in labels:
                            j = labels.index(lab)
                            met[f"err_at_{lab.replace('_' + m, '')}_pct"] = 100 * (pred[j] - true[j]) / true[j]
                    reps.append(met)
                rows_acc.append({"sampling": m, "extremity": ext, "K": K,
                                 **{k: float(np.nanmean([q[k] for q in reps])) for k in reps[0]}})
            # decisions: true 2-day cost on the whole unseen set, relative to x*
            base_cost = inv[labels.index("x_star")] + np.nanmean(Qg[labels.index("x_star")])
            row = {"sampling": m, "extremity": ext, "true_cost_xstar": base_cost}
            if f"x_emb_{m}" in labels:
                j = labels.index(f"x_emb_{m}")
                row["rel_cost_xemb_pct"] = 100 * (inv[j] + np.nanmean(Qg[j]) - base_cost) / base_cost
            row["rel_cost_xlp_pct"] = 100 * (inv[labels.index("x_lp")] + np.nanmean(Qg[labels.index("x_lp")]) - base_cost) / base_cost
            if c.gen_reoptimize:
                sub = np.random.default_rng(c.gen_seed + 99 + ei).choice(scg.N, size=min(c.gen_reopt_K, scg.N), replace=False)
                lam = fingerprint(model, Fg[sub], sc)
                emb = solve_embedded_nne(ctx.grid_w, 1.0, model, sc, lam, ctx.s_emb)
                if emb.get("x") is not None:
                    tot, _, _ = true_cost(ctx.grid_w, scg, emb["x"][None], ctx.s2)
                    row.update(rel_cost_reopt_pct=100 * (tot[0] - base_cost) / base_cost,
                               reopt_solve_time=emb["solve_time"], reopt_gap=emb["mip_gap"])
            rows_dec.append(row)
            log(f"   {m}: " + ", ".join(f"K={r['K']}: {r['rel_mae_pct']:.1f}%" for r in rows_acc if r["sampling"] == m))
        save_unit(path, "generalisation_acc", rows_acc, {"decision_rows": rows_dec})
        aggregate(ctx.rd)


def block_T(ctx: Ctx):
    c = ctx.c
    s_t = replace(ctx.s_full, time_limit=c.timing_limit)
    # ---------------- full model: grow until it takes longer than the threshold
    sizes_full = []
    for h in sorted(c.timing_hours):
        first_over = False
        for k, N in enumerate(sorted(c.timing_scenarios)):
            path = os.path.join(ctx.runs, f"timing_full_h{h}_n{N}.json")
            if os.path.exists(path) and not ctx.force:
                with open(path) as f:
                    row = json.load(f)["rows"][0]
            else:
                est_vars = N * h * 81
                if est_vars > c.timing_max_vars:
                    log(f"   full model {N} x {h} h: ~{est_vars:,.0f} variables > timing_max_vars, stop")
                    row = {"hours": h, "N": N, "skipped": True}
                    save_unit(path, "timing_full", [row])
                    first_over = first_over or k == 0
                    break
                log(f"######## T: full model {N} scenarios x {h} h ...")
                sc = inputs(gen_raw(ctx.gen, N, h, 1.0, c.timing_seed), make_grid(ctx.base.grid, h), ctx.vars)
                r = solve_extensive(make_grid(ctx.base.grid, h), sc, s_t)
                row = {"hours": h, "days": h / 24, "N": N, "scenario_hours": N * h,
                       **{k2: r.get(k2) for k2 in ("solve_time", "build_time", "wall_time", "status", "mip_gap",
                                                   "n_vars", "n_int_vars", "n_constrs", "objective", "error")}}
                if r.get("x") is not None:
                    row["x"] = np.asarray(r["x"]).tolist()
                save_unit(path, "timing_full", [row])
                log(f"   {row.get('solve_time')} s, status {row.get('status')}, gap {row.get('mip_gap')}"
                    + (f", ERROR {row['error']}" if row.get("error") else ""))
            sizes_full.append((h, N))
            over = row.get("skipped") or row.get("error") or row.get("status") != 2 or \
                (row.get("solve_time") or 0) > c.timing_threshold
            if over:
                first_over = first_over or k == 0
                break
        aggregate(ctx.rd)
        if first_over:
            log(f"   full model already exceeds the threshold at the smallest N for {h} h -> stop growing the horizon")
            break
    fit = fit_full_times(ctx.rd, c)

    # ---------------- embedded model on the same sizes + the large plan
    name = c.base_name(c.timing_method)
    if not os.path.exists(os.path.join(ctx.runs, name, "result.json")):
        run_network(ctx, c.timing_method, max(c.train_sizes), c.arch.phi_hidden[0], "D")
    model, sc, res = load_network(ctx, name)
    total_surrogate_offline = res["accuracy"]["datagen_time_s"] + res["accuracy"]["train_time_s"]
    for (h, N) in sizes_full + [(c.large_hours, c.large_scenarios)]:
        path = os.path.join(ctx.runs, f"timing_emb_h{h}_n{N}.json")
        if os.path.exists(path) and not ctx.force:
            continue
        log(f"######## T: embedded model {N} scenarios x {h} h ...")
        t0 = time.perf_counter()
        raw = gen_raw(ctx.gen, N, h, 1.0, c.timing_seed)
        Fw = inputs(cut_windows(raw, ctx.wh), ctx.grid_w, ctx.vars).features("raw")
        lam = fingerprint(model, Fw, sc)
        t_fp = time.perf_counter() - t0
        grid_h = make_grid(ctx.base.grid, h)
        emb = solve_embedded_nne(grid_h, h / ctx.wh, model, sc, lam, ctx.s_emb)
        row = {"hours": h, "days": h / 24, "N": N, "scenario_hours": N * h, "method": c.timing_method,
               "fingerprint_time": t_fp, "n_windows": len(Fw), "offline_time": total_surrogate_offline,
               **{k: emb.get(k) for k in ("solve_time", "status", "mip_gap", "n_binaries", "surrogate_objective")},
               "full_predicted_time": predict_time(fit, N, h)}
        if (h, N) == (c.large_hours, c.large_scenarios) and c.large_eval and emb.get("x") is not None:
            row.update(evaluate_large(ctx, raw, grid_h, emb["x"], res))
        if emb.get("x") is not None:
            row["x"] = emb["x"].tolist()
        save_unit(path, "timing_emb", [row])
        log(f"   fingerprint {t_fp:.1f} s, solve {emb['solve_time']:.1f} s, gap {emb.get('mip_gap')}; "
            f"full model predicted {row['full_predicted_time']:.3g} s")
        aggregate(ctx.rd)


def evaluate_large(ctx: Ctx, raw, grid_h, x_large, res_dec) -> dict:
    """Exact cost of the large-plan surrogate solution and of reference plans on the large scenario set."""
    plans = {"x_emb_large": x_large, "x_star_small": ctx.x_star, "x_lp": ctx.x_lp}
    if res_dec.get("x_emb") is not None:
        plans["x_emb_small"] = np.array(res_dec["x_emb"])
    log(f"   exact evaluation of {len(plans)} plans on {raw.shape[0]} x {raw.shape[1]} h ...")
    t0 = time.perf_counter()
    tot, op, _ = true_cost(grid_h, inputs(raw, grid_h, ctx.vars), np.vstack(list(plans.values())), ctx.s_long)
    best = float(np.nanmin(tot))
    out = {"large_eval_time": time.perf_counter() - t0}
    for (k, _), v in zip(plans.items(), tot):
        out[f"large_cost_{k}"] = float(v)
        out[f"large_rel_to_best_{k}_pct"] = 100 * (v - best) / best
    return out


def fit_full_times(rd: str, c: NNEExpConfig) -> dict:
    """log t = a + b log N + d log hours  on the solved (status 2) full-model timings; fallback log t ~ log(N*h)."""
    rows = []
    for f in os.listdir(os.path.join(rd, "runs")):
        if f.startswith("timing_full_"):
            with open(os.path.join(rd, "runs", f)) as fh:
                rows += json.load(fh)["rows"]
    ok = [r for r in rows if r.get("status") == 2 and (r.get("solve_time") or 0) > 0]
    fit = {"n_points": len(ok)}
    if len(ok) >= 2:
        t = np.log([r["solve_time"] for r in ok])
        N = np.log([r["N"] for r in ok]); H = np.log([r["hours"] for r in ok])
        if len(ok) >= 4 and np.ptp(N) > 0 and np.ptp(H) > 0:
            A = np.column_stack([np.ones_like(N), N, H])
            coef = np.linalg.lstsq(A, t, rcond=None)[0]
            fit.update(kind="logN_logH", a=coef[0], b_N=coef[1], b_H=coef[2])
            resid = t - A @ coef
        else:
            A = np.column_stack([np.ones_like(N), N + H])
            coef = np.linalg.lstsq(A, t, rcond=None)[0]
            fit.update(kind="log_size", a=coef[0], b_size=coef[1])
            resid = t - A @ coef
        fit["rmse_log"] = float(np.sqrt(np.mean(resid ** 2)))
        fit["large_predicted_s"] = predict_time(fit, c.large_scenarios, c.large_hours)
    save_unit(os.path.join(rd, "runs", "timing_fit.json"), "timing_fit", [fit])
    if fit.get("large_predicted_s"):
        log(f"   fit ({fit['kind']}): predicted full-model time for {c.large_scenarios} x {c.large_hours} h = "
            f"{fit['large_predicted_s']:.3g} s ({fit['large_predicted_s'] / 86400:.2f} days)")
    return fit


def predict_time(fit: dict, N: int, h: int) -> float:
    if fit.get("kind") == "logN_logH":
        return float(np.exp(fit["a"] + fit["b_N"] * np.log(N) + fit["b_H"] * np.log(h)))
    if fit.get("kind") == "log_size":
        return float(np.exp(fit["a"] + fit["b_size"] * np.log(N * h)))
    return float("nan")


# =====================================================================================================
#                                          aggregation + main
# =====================================================================================================
def aggregate(rd: str):
    runs = os.path.join(rd, "runs")
    tables: Dict[str, list] = {}
    for root, _, files in os.walk(runs):
        for f in files:
            if not f.endswith(".json"):
                continue
            with open(os.path.join(root, f)) as fh:
                d = json.load(fh)
            if d.get("table") == "network":
                tables.setdefault("accuracy", []).append(d["accuracy"])
                tables.setdefault("decisions", []).append(d["decision"])
            elif "table" in d:
                tables.setdefault(d["table"], []).extend(d["rows"])
                if "decision_rows" in d:
                    tables.setdefault("generalisation_dec", []).extend(d["decision_rows"])
    for k, rows in tables.items():
        df = pd.DataFrame(rows)
        df = df.drop(columns=[c for c in df.columns if c == "x"], errors="ignore")
        df.to_csv(os.path.join(rd, f"{k}.csv"), index=False)
    try:
        import nne_plots
        nne_plots.make_all(rd)
    except Exception as e:
        log(f"plotting failed (data is saved; re-run python nne_plots.py {rd}): {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny version of everything (minutes)")
    ap.add_argument("--only", type=str, default=None, help="comma separated subset of V,D,N,G,T")
    ap.add_argument("--force", action="store_true", help="recompute finished units")
    args = ap.parse_args()
    base, c = ExperimentConfig(), NNEExpConfig()
    if args.quick:
        quick_overrides(c, base)
    if args.only:
        c.experiments = [s.strip().upper() for s in args.only.split(",")]
    ensure_dir(c.results_dir)
    sys.stdout = Tee(os.path.join(c.results_dir, "log.txt")); sys.stderr = sys.stdout
    with open(os.path.join(c.results_dir, "settings.json"), "w") as f:
        json.dump({"nne": asdict(c), "base": base.to_dict()}, f, indent=1, default=jsonable)
    t0 = time.perf_counter()
    log(f"=== NN-E run {'(QUICK) ' if args.quick else ''}-> {c.results_dir}: blocks {c.experiments} ===")
    ctx = Ctx(c, base, args.force)
    blocks = {"V": block_V, "D": block_D, "N": block_N, "G": block_G, "T": block_T}
    if any(b in c.experiments for b in "DNGT"):
        for m in SAMPLINGS:
            ctx.dataset(m)
    for b in c.experiments:
        try:
            blocks[b](ctx)
        except Exception as e:
            log(f"BLOCK {b} FAILED: {e}"); traceback.print_exc()
        aggregate(c.results_dir)
    log(f"=== done in {(time.perf_counter() - t0) / 3600:.2f} h ===")


if __name__ == "__main__":       # required on Windows (multiprocessing uses 'spawn')
    main()
