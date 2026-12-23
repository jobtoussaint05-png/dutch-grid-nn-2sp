"""
NN-E experiments with MIXED HORIZONS and a hand-made summary (thesis Ch. 3-4) - one run, crash-safe and resumable.

Idea
  The network predicts the expected second-stage cost PER HOUR of a scenario set from
      [ plan x / x_ub | summary s(Xi) of all hours of all scenarios | horizon T / 720 ].
  Training labels use a fixed budget of scenario-hours per plan: every plan gets ONE horizon
  T in {48, 96, 168, 336, 720} (round-robin) and N = budget / T scenarios of that horizon (15, 8, 4, 2, 1 for a budget
  of 720 h), from different months. Every (plan, scenario) is solved separately; subsets of a plan's scenarios
  give extra training rows. Long horizons with one scenario teach the effect of T, short horizons with many
  scenarios (from many months) teach the effect of the scenario distribution.

Order of the run (choose blocks with --only):
  (prep)  scenario pools per horizon, decision problem, x* (full model) and LP centre
  V  does T matter?    exact 672 h cost vs sum of windows of 48 / 96 / 168 / 336 h
  (data)  training data of the three sampling methods
  F  Experiment 1      summary groups added one by one (uniform and margin_lp, 4000 plans)
  D  Experiment 2      3 sampling methods x training sizes -> accuracy + decisions (full box AND sampling box)
  N  Experiment 3      widths of Phi_E
  G  Experiment 4      unseen sets: T x N x extremity, incl. 12 scenarios x 720 h; decisions + re-optimisation
  T  Experiment 5      full-model timings, extrapolation, embedded model on all sizes and the 240 x 720 h problem

Usage (project root):
  python nnt_experiments.py --quick        # tiny version of EVERYTHING (~10 min) - run this first
  python nnt_experiments.py                # the real run  -> results_nnt/
  python nnt_experiments.py --only V,D     # subset of blocks
  python nnt_experiments.py --force        # recompute finished units
  python nnt_plots.py results_nnt          # (re)make all figures
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from copy import deepcopy
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List

import numpy as np
import pandas as pd

from config import ExperimentConfig
from utils import config_hash, ensure_dir
from scenarios.generator import ScenarioGenerator
from optimization.model_data import R, I, TECHS, ScenarioInputs
from optimization.data_generation import solve_second_stage_table
from optimization.nnt_core import (make_grid, solve_extensive, true_cost, gen_set, stage2_cfg, min_widths, narrow_box,
                                   sample_box, solve_assignments, solve_embedded)
from ml.summary import Summariser, GROUPS, feature_names
from ml.nnt import (PlanData, build_rows, train_nnt, predict, regression_metrics, save_model, load_model,
                    NNTTrainCfg)

SAMPLINGS = ["uniform", "margin_lp", "margin_full"]


# =====================================================================================================
#                                          SETTINGS (edit here)
# =====================================================================================================
@dataclass
class NNTExpConfig:
    results_dir: str = "results_nnt_run2"
    # run 2 re-uses run 1 READ-ONLY: cached training data / G solves are looked up in these folders as well
    # (nothing there is ever written or deleted), and the full-model timings of run 1 are copied once.
    read_cache_dirs: List[str] = field(default_factory=lambda: [os.path.join("results_nnt", "cache")])
    reuse_runs_dir: str = os.path.join("results_nnt", "runs")
    reuse_prefixes: List[str] = field(default_factory=lambda: ["timing_full_"])
    experiments: List[str] = field(default_factory=lambda: ["V", "F", "D", "N", "G", "T"])

    # ---- horizons and training pools
    horizons: List[int] = field(default_factory=lambda: [48, 96, 168, 336, 720])
    t_max: float = 720.0                        # T is scaled by this in the network input
    pool_hours: int = 43_200                    # scenario-hours per horizon pool (900 x 48 h ... 60 x 720 h)
    pool_seed: int = 101

    # ---- training plans
    budget_hours: int = 720                     # scenario-hours per plan: N = round(budget / T) (min 1)
    n_samples: int = 4000                       # training plans per sampling method
    n_test: int = 400                           # held-out test plans per method
    train_sizes: List[int] = field(default_factory=lambda: [100, 500, 2000, 4000])
    sample_seed: int = 1
    n_subsets: int = 8                          # extra random subsets per plan (training rows)

    # ---- narrow margin box: [max(0, c - d), min(ub, c + d)],  d = max(frac * c, a)
    box_frac: float = 0.5
    box_min_renew_mw: float = 500.0             # a for wind / solar, in MW (converted to units)
    box_min_thermal_units: float = 2.0          # a for gas / coal (nuclear: [0, 1])
    box_min_storage_mwh: float = 200.0
    box_zero_prob: float = 0.3                  # variables that are 0 in the centre are 0 with this probability

    # ---- LP centre and decision problem
    lp_on_decision: bool = True                 # True: LP relaxation of the decision problem itself (run 2)
                                                # False: LP relaxation of lp_scenarios x lp_hours (run 1)
    lp_scenarios: int = 6
    lp_hours: int = 48
    lp_seed: int = 55
    dec_scenarios: int = 12
    dec_hours: int = 96
    dec_seed: int = 202

    # ---- summary function
    run_len: int = 12                           # persistence: runs of >= run_len hours
    n_bins: int = 256

    # ---- network + training
    width: int = 32                             # neurons per hidden layer (2 hidden layers)
    n_layers: int = 2
    widths: List[int] = field(default_factory=lambda: [8, 16, 32, 64])
    train: NNTTrainCfg = field(default_factory=NNTTrainCfg)

    # ---- F: feature groups
    feature_methods: List[str] = field(default_factory=lambda: ["uniform", "margin_lp"])

    # ---- V: does the horizon matter
    val_plans: int = 10
    val_scenarios: int = 5
    val_hours: int = 672                        # 4 weeks: divisible by all window lengths below
    val_windows: List[int] = field(default_factory=lambda: [48, 96, 168, 336])
    val_seed: int = 404

    # ---- G: generalisation
    gen_extremities: List[float] = field(default_factory=lambda: [1.0, 0.5, 1.5, 2.0])
    gen_scenarios: int = 12                     # per horizon and extremity: one scenario per month
    gen_N: List[int] = field(default_factory=lambda: [1, 4, 12])
    gen_reps: int = 5                           # random subsets for N < gen_scenarios
    gen_plans_base: int = 40                    # uniform test plans at extremity 1
    gen_plans_other: int = 20                   # ... at the other extremities
    gen_seed: int = 303
    gen_reoptimize: bool = True

    # ---- T: timing
    timing_hours: List[int] = field(default_factory=lambda: [48, 96, 192, 336, 720])
    timing_scenarios: List[int] = field(default_factory=lambda: [6, 12, 24, 48, 96, 240])
    timing_threshold: float = 300.0
    timing_limit: float = 900.0
    timing_max_vars: float = 3e6
    timing_seed: int = 505
    timing_method: str = "margin_lp"            # network whose embedded model is timed on all sizes
    timing_box: str = "sampling"                # "sampling" or "full"
    large_methods: List[str] = field(default_factory=lambda: ["margin_lp", "margin_full"])
    large_scenarios: int = 240
    large_hours: int = 720
    large_eval: bool = True

    # ---- solver
    full_time_limit: float = 3600.0
    emb_time_limit: float = 300.0
    emb_gap: float = 1e-3
    s2_base_limit: float = 10.0                 # stage-2 time limit = base * T / 48 ...
    s2_cap: float = 120.0                       # ... at most this
    max_label_gap: float = 0.01                 # stage-2 solves with a larger final gap are not used as labels
    probe_plans: int = 4                        # timing probe before data generation

    def n_per_plan(self, T: int) -> int:
        return max(1, int(round(self.budget_hours / T)))

    def net_name(self, method: str, n: int, width: int, groups: int) -> str:
        return f"{method}_n{n}_w{width}_g{groups}"

    def base_name(self, method: str) -> str:
        return self.net_name(method, max(self.train_sizes), self.width, len(GROUPS))


def quick_overrides(c: NNTExpConfig):
    """Tiny settings: SAME code path, fits a size-limited Gurobi licence, finishes in minutes."""
    c.results_dir = "results_nnt_quick"
    c.read_cache_dirs, c.reuse_runs_dir = [], ""
    c.horizons, c.t_max, c.pool_hours, c.budget_hours = [4, 8], 8.0, 96, 16
    c.n_samples, c.n_test, c.train_sizes, c.n_subsets = 30, 10, [10, 30], 3
    c.lp_scenarios, c.lp_hours, c.dec_scenarios, c.dec_hours = 2, 4, 2, 8
    c.run_len = 3
    c.widths = [8, 16]
    c.train = NNTTrainCfg(epochs=15, patience=5, batch_size=32)
    c.val_plans, c.val_scenarios, c.val_hours, c.val_windows = 3, 2, 8, [4]
    c.gen_extremities, c.gen_scenarios, c.gen_N, c.gen_reps = [1.0, 2.0], 4, [1, 4], 2
    c.gen_plans_base, c.gen_plans_other = 5, 3
    c.timing_hours, c.timing_scenarios, c.timing_threshold, c.timing_limit = [4, 8], [1, 2], 1.0, 5.0
    c.large_scenarios, c.large_hours = 3, 8
    c.full_time_limit, c.emb_time_limit, c.s2_cap = 60.0, 20.0, 5.0
    c.probe_plans = 2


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
    def __init__(self, c: NNTExpConfig, base: ExperimentConfig, force: bool):
        self.c, self.base, self.force = c, base, force
        self.rd = ensure_dir(c.results_dir)
        self.runs = ensure_dir(os.path.join(c.results_dir, "runs"))
        self.cache = ensure_dir(os.path.join(c.results_dir, "cache"))
        self._reuse_units()
        self.vars = base.scenario.variables
        s = base.solver
        self.s_base = s
        self.s_full = replace(s, time_limit=c.full_time_limit)
        self.s_emb = replace(s, time_limit=c.emb_time_limit, mip_gap=c.emb_gap)
        self.gen = ScenarioGenerator(deepcopy(base.scenario), os.path.join("results", "cache"))
        self.sm = Summariser(self.gen.df[self.vars].values, run_len=c.run_len, n_bins=c.n_bins)
        self._grids = {}
        self.ub = self.grid(c.horizons[0]).x_upper()
        with open(os.path.join(self.rd, "summary_thresholds.json"), "w") as f:
            json.dump(self.sm.thresholds(), f, indent=1)

        log("generating scenario pools ...")
        self.pools, self.pool_stats, self.pool_months = {}, {}, {}
        for T in c.horizons:
            n = max(1, c.pool_hours // T)
            raw, months = gen_set(self.gen, n, T, 1.0, c.pool_seed + T)
            self.pools[T] = ScenarioInputs(raw, self.grid(T), self.vars)
            self.pool_stats[T] = self.sm.scenario_stats(raw)
            self.pool_months[T] = months
            log(f"   T = {T:4d} h: {n} scenarios, {c.n_per_plan(T)} per plan")
        raw_dec, _ = gen_set(self.gen, c.dec_scenarios, c.dec_hours, 1.0, c.dec_seed)
        self.grid_dec = self.grid(c.dec_hours)
        self.dec = ScenarioInputs(raw_dec, self.grid_dec, self.vars)
        self.F_dec = self.sm.summarise(raw_dec)
        self._centres()
        self.data: Dict[str, dict] = {}
        self.rows_cache: Dict[tuple, object] = {}

    def cached(self, name: str) -> str:
        """Path of a cache file: the own cache if it exists there, else a READ-ONLY copy in read_cache_dirs,
        else the own cache (where it will be written)."""
        own = os.path.join(self.cache, name)
        if os.path.exists(own) or self.force:
            return own
        for d in self.c.read_cache_dirs:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
        return own

    def _reuse_units(self):
        """Copies finished units of an earlier run that do not depend on the changed settings (timings)."""
        src = self.c.reuse_runs_dir
        if not src or not os.path.isdir(src) or self.force:
            return
        n = 0
        for f in os.listdir(src):
            if any(f.startswith(p) for p in self.c.reuse_prefixes) and not os.path.exists(os.path.join(self.runs, f)):
                with open(os.path.join(src, f)) as fi, open(os.path.join(self.runs, f), "w") as fo:
                    fo.write(fi.read())
                n += 1
        if n:
            log(f"re-used {n} finished units from {src}")

    def grid(self, T: int):
        if T not in self._grids:
            self._grids[T] = make_grid(self.base.grid, T)
        return self._grids[T]

    def s2(self, T: int):
        return stage2_cfg(self.s_base, T, self.c.s2_base_limit, self.c.s2_cap)

    # ------------------------------------------------------------------ x* (full model) and LP centre
    def _centres(self):
        c = self.c
        key = config_hash(self.base.grid, self.base.scenario,
                          {k: getattr(c, k) for k in ("dec_scenarios", "dec_hours", "dec_seed", "lp_scenarios",
                                                      "lp_hours", "lp_seed", "full_time_limit", "s2_base_limit",
                                                      "s2_cap")}, {"lp_on_decision": c.lp_on_decision})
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
            if c.lp_on_decision:
                log(f"LP relaxation of the decision problem ({c.dec_scenarios} x {c.dec_hours} h) ...")
                lp = solve_extensive(self.grid_dec, self.dec, self.s_full, relax=True)
            else:
                log(f"LP relaxation ({c.lp_scenarios} x {c.lp_hours} h) ...")
                grid_lp = self.grid(c.lp_hours)
                raw_lp, _ = gen_set(self.gen, c.lp_scenarios, c.lp_hours, 1.0, c.lp_seed)
                lp = solve_extensive(grid_lp, ScenarioInputs(raw_lp, grid_lp, self.vars), self.s_full, relax=True)
            if lp.get("x") is None:
                raise RuntimeError(f"LP relaxation gave no solution: {lp}")
            log(f"   LP objective {lp['objective']:.4e}, {lp['solve_time']:.1f} s")
            x_lp_int = np.array(lp["x"]); x_lp_int[: R * I] = np.rint(x_lp_int[: R * I])
            tot, op, _ = true_cost(self.grid_dec, self.dec, np.vstack([full["x"], x_lp_int]), self.s2(c.dec_hours))
            d = {"full": full, "lp": lp, "x_star": full["x"], "x_lp": lp["x"], "x_lp_int": x_lp_int,
                 "true_cost_xstar": float(tot[0]), "true_cost_xlp": float(tot[1]),
                 "op_per_hour_xstar": float(op[0] / c.dec_hours)}
            with open(path, "w") as f:
                json.dump(d, f, indent=1, default=jsonable)
        self.full, self.lp = d["full"], d["lp"]
        self.x_star, self.x_lp = np.array(d["x_star"], float), np.array(d["x_lp_int"], float)
        self.x_lp_cont = np.array(d["x_lp"], float)
        self.cost_xstar, self.cost_xlp = d["true_cost_xstar"], d["true_cost_xlp"]
        self.oph_xstar = d["op_per_hour_xstar"]
        self.boxes = {"uniform": (np.zeros_like(self.ub), self.ub.copy())}
        a = min_widths(self.grid_dec, c.box_min_renew_mw, c.box_min_thermal_units, c.box_min_storage_mwh)
        self.boxes["margin_lp"] = narrow_box(self.grid_dec, self.x_lp_cont, c.box_frac, a)
        self.boxes["margin_full"] = narrow_box(self.grid_dec, self.x_star, c.box_frac, a)
        pd.DataFrame({"var": self.grid_dec.x_names(), "ub": self.ub, "x_star": self.x_star, "x_lp": self.x_lp_cont,
                      "box_margin_lp_lo": self.boxes["margin_lp"][0], "box_margin_lp_hi": self.boxes["margin_lp"][1],
                      "box_margin_full_lo": self.boxes["margin_full"][0],
                      "box_margin_full_hi": self.boxes["margin_full"][1]}
                     ).to_csv(os.path.join(self.rd, "centre_plans.csv"), index=False)
        save_unit(os.path.join(self.runs, "centres.json"), "centres", [{
            "full_objective": self.full["objective"], "full_solve_time": self.full["solve_time"],
            "full_gap": self.full["mip_gap"], "full_n_vars": self.full["n_vars"], "lp_objective": self.lp["objective"],
            "lp_solve_time": self.lp["solve_time"], "true_cost_xstar": self.cost_xstar, "true_cost_xlp": self.cost_xlp,
            "lp_centre_regret_pct": 100 * (self.cost_xlp - self.cost_xstar) / self.cost_xstar,
            **{f"xstar_{k}": v for k, v in capacity(self.grid_dec, self.x_star).items()},
            **{f"xlp_{k}": v for k, v in capacity(self.grid_dec, self.x_lp).items()}}])

    # ------------------------------------------------------------------ training data per sampling method
    def _plans(self, method: str):
        c = self.c
        n = c.n_samples + c.n_test
        seed = c.sample_seed + SAMPLINGS.index(method)
        lo, hi = self.boxes[method]
        if method == "uniform":
            X = sample_box(lo, hi, n, seed)
        else:
            centre = self.x_lp_cont if method == "margin_lp" else self.x_star
            X = sample_box(lo, hi, n, seed, zero_mask=centre <= 1e-6, zero_prob=c.box_zero_prob)
        T_plan = np.array([c.horizons[s % len(c.horizons)] for s in range(n)])
        rng = np.random.default_rng(seed + 7)
        kmax = max(c.n_per_plan(T) for T in c.horizons)
        idx = np.full((n, kmax), -1, dtype=np.int64)
        for s in range(n):
            T = int(T_plan[s]); k = c.n_per_plan(T)
            months = self.pool_months[T]
            order = rng.permutation(len(months))
            chosen, used = [], set()
            for j in order:                                   # first: one scenario per month
                if months[j] not in used:
                    chosen.append(j); used.add(months[j])
                if len(chosen) == k:
                    break
            for j in order:                                   # more than 12: fill up with other scenarios
                if len(chosen) == k:
                    break
                if j not in chosen:
                    chosen.append(j)
            idx[s, :len(chosen)] = chosen
        return X, T_plan, idx

    def _data_key(self, method: str, T: int) -> str:
        c = self.c
        lo, hi = self.boxes[method]
        return config_hash(self.base.grid, self.base.scenario, {
            "m": method, "T": T, "n": c.n_samples + c.n_test, "seed": c.sample_seed, "budget": c.budget_hours,
            "horizons": c.horizons, "pool": [c.pool_hours, c.pool_seed], "box": [np.round(lo, 3).tolist(),
            np.round(hi, 3).tolist(), c.box_zero_prob], "s2": [self.s_base.stage2_mip_gap, c.s2_base_limit, c.s2_cap]})

    def data_cached(self, method: str) -> bool:
        return all(os.path.exists(self.cached(f"data_{method}_T{T}_{self._data_key(method, T)}.npz"))
                   for T in self.c.horizons)

    def dataset(self, method: str) -> dict:
        if method in self.data:
            return self.data[method]
        c = self.c
        X, T_plan, idx = self._plans(method)
        Q, GAP, RT = (np.full(idx.shape, np.nan) for _ in range(3))
        info = {"sampling": method, "n_plans": len(X)}
        total_time = 0.0
        for T in sorted(c.horizons, reverse=True):
            name = f"data_{method}_T{T}_{self._data_key(method, T)}.npz"
            path = self.cached(name)
            rows = np.where(T_plan == T)[0]
            if os.path.exists(path) and not self.force:
                z = np.load(path)
                q, g, r, dt = z["Q"], z["GAP"], z["RT"], float(z["time"])
            else:
                n_solves = int((idx[rows] >= 0).sum())
                log(f"[data] {method}, T = {T} h: {n_solves:,} second-stage solves ({len(rows)} plans, "
                    f"time limit {self.s2(T).stage2_time_limit:.0f} s) ...")
                t0 = time.perf_counter()
                q, g, r = solve_assignments(X[rows], T_plan[rows], idx[rows], {T: self.grid(T)},
                                            {T: self.pools[T]}, {T: self.s2(T)}, self.s_base.n_workers, log,
                                            f"{method} T={T}")
                dt = time.perf_counter() - t0
                np.savez_compressed(os.path.join(self.cache, name), Q=q, GAP=g, RT=r, time=dt)
            Q[rows], GAP[rows], RT[rows] = q, g, r
            total_time += dt
            m = idx[rows] >= 0
            lim = self.s2(T).stage2_time_limit
            info.update({f"T{T}_solves": int(m.sum()), f"T{T}_time_s": dt,
                         f"T{T}_mean_solve_s": float(np.nanmean(r[m])) if m.any() else np.nan,
                         f"T{T}_hit_limit": int((r[m] >= lim - 0.05).sum()),
                         f"T{T}_gap_above_max": int((np.nan_to_num(g[m], nan=1.0) > c.max_label_gap).sum()),
                         f"T{T}_failed": int(np.isnan(q[m]).sum())})
        bad = (idx >= 0) & ((np.nan_to_num(GAP, nan=1.0) > c.max_label_gap) | np.isnan(Q))
        Q_acc = np.where(bad, np.nan, Q)
        info.update(time_s=total_time, n_solves=int((idx >= 0).sum()), n_rejected=int(bad.sum()))
        log(f"[data] {method}: {info['n_solves']:,} solves in {total_time / 60:.1f} min, "
            f"{info['n_rejected']} not used (gap > {100 * c.max_label_gap:.0f} % or failed)")
        save_unit(os.path.join(self.runs, f"datagen_{method}.json"), "datagen", [info])
        pdat = PlanData(X, T_plan, idx, Q_acc)
        d = {"all": pdat, "train": pdat.subset(np.arange(c.n_samples)),
             "test": pdat.subset(np.arange(c.n_samples, len(X))), "time": total_time,
             "solves_per_plan": (idx >= 0).sum(1)}
        self.data[method] = d
        return d

    def rows(self, method: str, part: str, n: int | None = None):
        """Training rows of the first n training plans (with subsets) or test rows (full lists only)."""
        key = (method, part, n)
        if key not in self.rows_cache:
            d = self.dataset(method)
            if part == "train":
                self.rows_cache[key] = build_rows(d["train"].subset(np.arange(n)), self.pool_stats, self.sm,
                                                  self.c.n_subsets, seed=11 + n)
            else:
                self.rows_cache[key] = build_rows(d["test"], self.pool_stats, self.sm, 0, seed=0)
        return self.rows_cache[key]


def probe_timing(ctx: Ctx):
    """Times a few stage-2 solves per horizon and prints an estimate of the data-generation time."""
    c = ctx.c
    if all(ctx.data_cached(m) for m in SAMPLINGS) and not ctx.force:
        return
    path = os.path.join(ctx.runs, "probe.json")
    X = sample_box(*ctx.boxes["margin_lp"], c.probe_plans, 999)
    rows, est = [], 0.0
    for T in c.horizons:
        idx = np.zeros((c.probe_plans, 1), dtype=np.int64)
        _, _, rt = solve_assignments(X, np.full(c.probe_plans, T), idx, {T: ctx.grid(T)}, {T: ctx.pools[T]},
                                     {T: ctx.s2(T)}, 1, lambda *_: None, "probe")
        n_all = 3 * (c.n_samples + c.n_test) / len(c.horizons) * c.n_per_plan(T)
        est += n_all * float(np.mean(rt)) / ctx.s_base.n_workers
        rows.append({"hours": T, "mean_solve_s": float(np.mean(rt)), "max_solve_s": float(np.max(rt)),
                     "solves_all_methods": n_all})
        log(f"   probe T = {T:4d} h: {np.mean(rt):.2f} s per solve (max {np.max(rt):.2f} s)")
    log(f"   ESTIMATED data generation (3 methods, {ctx.s_base.n_workers} workers): {est / 3600:.1f} h")
    save_unit(path, "probe", rows, {"estimate_h": est / 3600})


# =====================================================================================================
#                                   one network: train + accuracy + decision
# =====================================================================================================
def run_network(ctx: Ctx, method: str, n: int, width: int, groups: int, block: str, decide: bool = True) -> dict:
    c = ctx.c
    name = c.net_name(method, n, width, groups)
    out = ensure_dir(os.path.join(ctx.runs, name))
    rpath = os.path.join(out, "result.json")
    if os.path.exists(rpath) and not ctx.force:
        with open(rpath) as f:
            res = json.load(f)
        if res.get("decided", False) or not decide:
            log(f"skip {name} (done)")
            return res
    log(f"######## {name}  [{block}]")
    d = ctx.dataset(method)
    tr = ctx.rows(method, "train", n)
    model, sc, hist = train_nnt(tr, n, ctx.ub, groups, [width] * c.n_layers, c.t_max, c.train)
    save_model(os.path.join(out, "model.pt"), model, sc)
    pd.DataFrame({"train": hist["train"], "val": hist["val"]}).to_csv(os.path.join(out, "history.csv"),
                                                                      index_label="epoch")
    frac = float(d["solves_per_plan"][:n].sum()) / max(float(d["solves_per_plan"].sum()), 1.0)
    info = {"run": name, "sampling": method, "n_samples": n, "width": width, "groups": groups,
            "group_name": GROUPS[groups - 1][0], "block": block, "n_phi_neurons": width * c.n_layers,
            "train_time_s": hist["train_time"], "epochs_run": hist["epochs_run"], "best_val_loss": hist["best_val"],
            "n_rows": hist["n_rows"], "datagen_time_s": d["time"] * frac,
            "datagen_solves": int(d["solves_per_plan"][:n].sum())}

    # ---- accuracy: own test plans (also per horizon), common uniform test plans, x*
    acc = dict(info)
    te = ctx.rows(method, "test")
    p = predict(model, sc, te.x, te.f, te.t)
    acc.update(regression_metrics(p, te.y, "test_"))
    for T in c.horizons:
        mT = te.t == T
        acc[f"test_rel_mae_pct_T{T}"] = regression_metrics(p[mT], te.y[mT])["rel_mae_pct"] if mT.any() else np.nan
    teu = ctx.rows("uniform", "test")
    acc.update(regression_metrics(predict(model, sc, teu.x, teu.f, teu.t), teu.y, "testU_"))
    pred_xstar = float(predict(model, sc, ctx.x_star, ctx.F_dec, c.dec_hours)[0])
    acc["err_at_xstar_pct"] = 100 * (pred_xstar - ctx.oph_xstar) / ctx.oph_xstar
    log(f"   test rel-MAE {acc['test_rel_mae_pct']:.2f}% (uniform test {acc['testU_rel_mae_pct']:.2f}%), "
        f"error at x* {acc['err_at_xstar_pct']:+.2f}%  [{hist['epochs_run']} epochs, {hist['train_time']:.0f} s]")

    # ---- decisions on the decision problem: full box, and for margin methods also the sampling box
    decs, xs = [], {}
    if decide:
        boxes = [("full", None, None)]
        if method != "uniform":
            boxes.append(("sampling", *ctx.boxes[method]))
        for box, lo, hi in boxes:
            dec = dict(info, box=box)
            log(f"   embedded model [{box} box] (limit {c.emb_time_limit:.0f} s) ...")
            emb = solve_embedded(ctx.grid_dec, model, sc, ctx.F_dec, c.dec_hours, ctx.s_emb, lo, hi)
            dec.update({k: emb[k] for k in ("solve_time", "build_time", "status", "n_vars", "n_binaries",
                                            "n_constrs", "surrogate_objective", "mip_gap")})
            x = emb.get("x")
            if x is not None:
                tot, op, _ = true_cost(ctx.grid_dec, ctx.dec, x[None], ctx.s2(c.dec_hours))
                pred_x = float(predict(model, sc, x, ctx.F_dec, c.dec_hours)[0])
                oph = op[0] / c.dec_hours
                surr_star = ctx.grid_dec.invest_cost(ctx.x_star) + c.dec_hours * pred_xstar
                dec.update({
                    "true_cost": float(tot[0]), "true_cost_xstar": ctx.cost_xstar,
                    "regret_pct": 100 * (tot[0] - ctx.cost_xstar) / ctx.cost_xstar,
                    "nn_err_at_x_pct": 100 * (pred_x - oph) / oph, "err_at_xstar_pct": acc["err_at_xstar_pct"],
                    "surrogate_prefers_emb": float(emb["surrogate_objective"] <= surr_star * (1 + 1e-9)),
                    "x_dist_norm_l1": float(np.mean(np.abs(x - ctx.x_star) / np.maximum(ctx.ub, 1))),
                    "speedup_vs_full": ctx.full["solve_time"] / max(emb["solve_time"], 1e-9),
                    "full_solve_time": ctx.full["solve_time"],
                    **{f"emb_{k}": v for k, v in capacity(ctx.grid_dec, x).items()},
                    **{f"full_{k}": v for k, v in capacity(ctx.grid_dec, ctx.x_star).items()}})
                xs[box] = x.tolist()
                log(f"   [{box} box] regret {dec['regret_pct']:.2f}%  NN error at x_emb {dec['nn_err_at_x_pct']:+.1f}%"
                    f"  {emb['solve_time']:.0f} s, gap {emb['mip_gap']:.3f}, {emb['n_binaries']} binaries")
            decs.append(dec)
    res = {"table": "network", "accuracy": acc, "decisions": decs, "decided": decide,
           "x_emb": xs.get("full"), "x_emb_box": xs.get("sampling"), "x_names": ctx.grid_dec.x_names()}
    with open(rpath, "w") as f:
        json.dump(res, f, indent=1, default=jsonable)
    return res


def get_base_network(ctx: Ctx, method: str):
    c = ctx.c
    name = c.base_name(method)
    res = run_network(ctx, method, max(c.train_sizes), c.width, len(GROUPS), "D", True)
    model, sc = load_model(os.path.join(ctx.runs, name, "model.pt"))
    return model, sc, res


# =====================================================================================================
#                                                  blocks
# =====================================================================================================
def block_V(ctx: Ctx):
    c = ctx.c
    path = os.path.join(ctx.runs, "window_validation.json")
    if os.path.exists(path) and not ctx.force:
        log("skip V (done)"); return
    log(f"######## V: exact {c.val_hours} h cost vs sum of windows of {c.val_windows} h")
    Xv = np.vstack([sample_box(*ctx.boxes["uniform"], c.val_plans, c.val_seed), ctx.x_star, ctx.x_lp])
    labels = [f"uniform_{i}" for i in range(c.val_plans)] + ["x_star", "x_lp"]
    raw, _ = gen_set(ctx.gen, c.val_scenarios, c.val_hours, 1.0, c.val_seed)
    gl = ctx.grid(c.val_hours)
    t0 = time.perf_counter()
    Q_exact = solve_second_stage_table(gl, ScenarioInputs(raw, gl, ctx.vars), Xv, ctx.s2(c.val_hours))
    times = {"exact": time.perf_counter() - t0}
    rows = []
    for wh in c.val_windows:
        nw = c.val_hours // wh
        win = raw.reshape(c.val_scenarios, nw, wh, raw.shape[2]).reshape(-1, wh, raw.shape[2])
        gw = ctx.grid(wh)
        t0 = time.perf_counter()
        Qw = solve_second_stage_table(gw, ScenarioInputs(win, gw, ctx.vars), Xv, ctx.s2(wh))
        times[f"w{wh}"] = time.perf_counter() - t0
        Qs = Qw.reshape(len(Xv), c.val_scenarios, nw).sum(2)
        for p in range(len(Xv)):
            for s in range(c.val_scenarios):
                rows.append({"window_hours": wh, "plan": labels[p], "scenario": s, "exact": Q_exact[p, s],
                             "windows_sum": Qs[p, s], "rel_diff_pct": 100 * (Qs[p, s] - Q_exact[p, s]) / Q_exact[p, s]})
        df = pd.DataFrame([r for r in rows if r["window_hours"] == wh])
        log(f"   windows of {wh:3d} h - exact: mean {df.rel_diff_pct.mean():+.2f}%, mean |.| "
            f"{df.rel_diff_pct.abs().mean():.2f}%, max |.| {df.rel_diff_pct.abs().max():.2f}%")
    save_unit(path, "window_validation", rows, {"times_s": times})


def block_F(ctx: Ctx):
    c = ctx.c
    for m in c.feature_methods:
        for g in range(1, len(GROUPS) + 1):
            try:
                run_network(ctx, m, max(c.train_sizes), c.width, g, "F", decide=(g == len(GROUPS)))
            except Exception as e:
                log(f"RUN {m} groups={g} FAILED: {e}"); traceback.print_exc()
        aggregate(ctx.rd)


def block_D(ctx: Ctx):
    c = ctx.c
    for n in c.train_sizes:
        for m in SAMPLINGS:
            try:
                run_network(ctx, m, n, c.width, len(GROUPS), "D")
            except Exception as e:
                log(f"RUN {m} n={n} FAILED: {e}"); traceback.print_exc()
            aggregate(ctx.rd)


def block_N(ctx: Ctx):
    c = ctx.c
    for w in c.widths:
        for m in SAMPLINGS:
            try:
                run_network(ctx, m, max(c.train_sizes), w, len(GROUPS), "N")
            except Exception as e:
                log(f"RUN {m} w={w} FAILED: {e}"); traceback.print_exc()
            aggregate(ctx.rd)


def block_G(ctx: Ctx):
    c = ctx.c
    nets = {m: get_base_network(ctx, m) for m in SAMPLINGS}
    Tl = max(c.horizons)
    for ei, ext in enumerate(c.gen_extremities):
        path = os.path.join(ctx.runs, f"generalisation_ext{ext}.json")
        if os.path.exists(path) and not ctx.force:
            log(f"skip G ext={ext} (done)"); continue
        log(f"######## G: unseen scenario sets, extremity {ext}")
        n_u = c.gen_plans_base if ext == 1.0 else c.gen_plans_other
        plans = [sample_box(*ctx.boxes["uniform"], n_u, c.gen_seed + ei), ctx.x_star[None], ctx.x_lp[None]]
        labels = [f"uniform_{i}" for i in range(n_u)] + ["x_star", "x_lp"]
        for m, (_, _, res) in nets.items():
            if res.get("x_emb") is not None:
                plans.append(np.array(res["x_emb"])[None]); labels.append(f"x_emb_{m}")
            if res.get("x_emb_box") is not None:
                plans.append(np.array(res["x_emb_box"])[None]); labels.append(f"x_emb_box_{m}")
        P = np.vstack(plans)
        sets = {}
        for ti, T in enumerate(c.horizons):
            cname = f"gen_ext{ext}_T{T}_{config_hash(ctx.base.grid, P.round(3).tolist(), c.gen_scenarios, c.gen_seed)}.npz"
            cpath = ctx.cached(cname)
            raw, _ = gen_set(ctx.gen, c.gen_scenarios, T, ext, c.gen_seed + 1000 * (ei + 1) + T)
            if os.path.exists(cpath) and not ctx.force:
                Q = np.load(cpath)["Q"]
            else:
                log(f"   T = {T} h: {len(P)} plans x {c.gen_scenarios} scenarios ...")
                Q = solve_second_stage_table(ctx.grid(T), ScenarioInputs(raw, ctx.grid(T), ctx.vars), P, ctx.s2(T))
                np.savez_compressed(os.path.join(ctx.cache, cname), Q=Q)
            sets[T] = (raw, Q, ctx.sm.scenario_stats(raw))
        rng = np.random.default_rng(c.gen_seed + ei)
        rows_acc, rows_dec = [], []
        for m, (model, sc, res) in nets.items():
            for T, (raw, Q, st) in sets.items():
                for N in [k for k in c.gen_N if k <= c.gen_scenarios]:
                    reps = []
                    for r in range(1 if N == c.gen_scenarios else c.gen_reps):
                        sub = np.sort(rng.choice(c.gen_scenarios, size=N, replace=False))
                        F = ctx.sm.features(st[sub].sum(0, keepdims=True))[0]
                        pred = predict(model, sc, P, F, T)
                        true = np.nanmean(Q[:, sub], axis=1) / T
                        met = regression_metrics(pred[:n_u], true[:n_u])
                        for lab in ("x_star", "x_lp", f"x_emb_{m}", f"x_emb_box_{m}"):
                            if lab in labels:
                                j = labels.index(lab)
                                met[f"err_at_{lab.replace('_' + m, '')}_pct"] = 100 * (pred[j] - true[j]) / true[j]
                        reps.append(met)
                    rows_acc.append({"sampling": m, "extremity": ext, "hours": T, "N": N,
                                     **{k: float(np.nanmean([q.get(k, np.nan) for q in reps])) for k in reps[0]}})
            # decisions on the longest horizon with all scenarios (e.g. 12 x 720 h)
            raw, Q, st = sets[Tl]
            gl = ctx.grid(Tl)
            inv = np.array([gl.invest_cost(x) for x in P])
            tot = inv + np.nanmean(Q, axis=1)
            base_cost = tot[labels.index("x_star")]
            row = {"sampling": m, "extremity": ext, "hours": Tl, "N": c.gen_scenarios, "true_cost_xstar": base_cost,
                   "rel_cost_xlp_pct": 100 * (tot[labels.index("x_lp")] - base_cost) / base_cost}
            if f"x_emb_{m}" in labels:
                row["rel_cost_xemb_pct"] = 100 * (tot[labels.index(f"x_emb_{m}")] - base_cost) / base_cost
            if f"x_emb_box_{m}" in labels:
                row["rel_cost_xembbox_pct"] = 100 * (tot[labels.index(f"x_emb_box_{m}")] - base_cost) / base_cost
            if c.gen_reoptimize:
                F = ctx.sm.features(st.sum(0, keepdims=True))[0]
                variants = [("", None, None)] + ([("box_", *ctx.boxes[m])] if m != "uniform" else [])
                for tag, lo, hi in variants:
                    emb = solve_embedded(gl, model, sc, F, Tl, ctx.s_emb, lo, hi)
                    if emb.get("x") is not None:
                        t_re, _, _ = true_cost(gl, ScenarioInputs(raw, gl, ctx.vars), emb["x"][None], ctx.s2(Tl))
                        row.update({f"rel_cost_reopt_{tag}pct": 100 * (t_re[0] - base_cost) / base_cost,
                                    f"reopt_{tag}solve_time": emb["solve_time"], f"reopt_{tag}gap": emb["mip_gap"],
                                    **{f"reopt_{tag}{k}": v for k, v in capacity(gl, emb["x"]).items()}})
            rows_dec.append(row)
            big = [r for r in rows_acc if r["sampling"] == m and r["hours"] == Tl and r["N"] == c.gen_scenarios]
            log(f"   {m}: rel-MAE at {c.gen_scenarios} x {Tl} h = {big[0]['rel_mae_pct']:.1f}%"
                + (f", x_emb {row['rel_cost_xemb_pct']:+.2f}% vs x*" if "rel_cost_xemb_pct" in row else "")
                + (f", re-optimised {row['rel_cost_reopt_pct']:+.2f}%" if "rel_cost_reopt_pct" in row else "")
                + (f" | sampling box: x_emb {row['rel_cost_xembbox_pct']:+.2f}%" if "rel_cost_xembbox_pct" in row else "")
                + (f", re-optimised {row['rel_cost_reopt_box_pct']:+.2f}%" if "rel_cost_reopt_box_pct" in row else ""))
        save_unit(path, "generalisation_acc", rows_acc, {"decision_rows": rows_dec})
        aggregate(ctx.rd)


def block_T(ctx: Ctx):
    c = ctx.c
    s_t = replace(ctx.s_full, time_limit=c.timing_limit)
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
                raw, _ = gen_set(ctx.gen, N, h, 1.0, c.timing_seed)
                r = solve_extensive(ctx.grid(h), ScenarioInputs(raw, ctx.grid(h), ctx.vars), s_t)
                row = {"hours": h, "N": N, "scenario_hours": N * h,
                       **{k2: r.get(k2) for k2 in ("solve_time", "build_time", "wall_time", "status", "mip_gap",
                                                   "n_vars", "n_int_vars", "n_constrs", "objective", "error")}}
                save_unit(path, "timing_full", [row])
                log(f"   {row.get('solve_time')} s, status {row.get('status')}, gap {row.get('mip_gap')}"
                    + (f", ERROR {row['error']}" if row.get("error") else ""))
            if not row.get("skipped"):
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

    model, sc, res = get_base_network(ctx, c.timing_method)
    offline = res["accuracy"]["datagen_time_s"] + res["accuracy"]["train_time_s"]
    lo, hi = ctx.boxes[c.timing_method] if c.timing_box == "sampling" else (None, None)
    for (h, N) in sizes_full + [(c.large_hours, c.large_scenarios)]:
        path = os.path.join(ctx.runs, f"timing_emb_h{h}_n{N}.json")
        if os.path.exists(path) and not ctx.force:
            continue
        log(f"######## T: embedded model ({c.timing_method}, {c.timing_box} box) {N} scenarios x {h} h ...")
        raw, _ = gen_set(ctx.gen, N, h, 1.0, c.timing_seed)
        t0 = time.perf_counter()
        F = ctx.sm.summarise(raw)
        t_sum = time.perf_counter() - t0
        emb = solve_embedded(ctx.grid(h), model, sc, F, h, ctx.s_emb, lo, hi)
        row = {"hours": h, "N": N, "scenario_hours": N * h, "method": c.timing_method, "box": c.timing_box,
               "summary_time": t_sum, "offline_time": offline, "full_predicted_time": predict_time(fit, N, h),
               **{k: emb.get(k) for k in ("solve_time", "status", "mip_gap", "n_binaries", "surrogate_objective")}}
        save_unit(path, "timing_emb", [row])
        log(f"   summary {t_sum:.1f} s, solve {emb['solve_time']:.1f} s, gap {emb.get('mip_gap')}; "
            f"full model predicted {row['full_predicted_time']:.3g} s")
        aggregate(ctx.rd)
    if c.large_eval:
        evaluate_large(ctx, fit)


def evaluate_large(ctx: Ctx, fit: dict):
    """The large problem (e.g. 240 x 720 h): embedded plans of every network in large_methods (full box and
    sampling box, solved ON the large problem) and the plans found on the small decision problem, all evaluated
    exactly on the large problem. Costs are relative to the best plan and to x* of the decision problem."""
    c = ctx.c
    path = os.path.join(ctx.runs, "large_eval.json")
    if os.path.exists(path) and not ctx.force:
        log("skip large-problem evaluation (done)"); return
    h, N = c.large_hours, c.large_scenarios
    log(f"######## T: plans for the large problem ({N} x {h} h)")
    raw, _ = gen_set(ctx.gen, N, h, 1.0, c.timing_seed)
    gh = ctx.grid(h)
    F = ctx.sm.summarise(raw)
    plans, meta = {"x_star_small": ctx.x_star, "x_lp_small": ctx.x_lp}, {}
    meta["x_star_small"] = {"method": "full model", "box": "-", "solved_on": "decision problem", "solve_time":
                            ctx.full["solve_time"]}
    meta["x_lp_small"] = {"method": "LP relaxation (rounded)", "box": "-", "solved_on": "decision problem",
                          "solve_time": ctx.lp["solve_time"]}
    for m in c.large_methods:
        model, sc, res = get_base_network(ctx, m)
        for box, lo, hi in [("full", None, None), ("sampling", *ctx.boxes[m])]:
            emb = solve_embedded(gh, model, sc, F, h, ctx.s_emb, lo, hi)
            log(f"   {m} [{box} box] on the large problem: {emb['solve_time']:.1f} s, gap {emb.get('mip_gap')}")
            if emb.get("x") is not None:
                k = f"emb_large_{m}_{box}"
                plans[k] = emb["x"]
                meta[k] = {"method": m, "box": box, "solved_on": "large problem", "solve_time": emb["solve_time"],
                           "pred_cost_per_hour": emb.get("pred_cost_per_hour")}
        for box, key in [("full", "x_emb"), ("sampling", "x_emb_box")]:
            if res.get(key) is not None:
                k = f"emb_small_{m}_{box}"
                plans[k] = np.array(res[key])
                meta[k] = {"method": m, "box": box, "solved_on": "decision problem"}
    log(f"   exact evaluation of {len(plans)} plans on {N} x {h} h ...")
    t0 = time.perf_counter()
    tot, op, _ = true_cost(gh, ScenarioInputs(raw, gh, ctx.vars), np.vstack(list(plans.values())), ctx.s2(h))
    best, ref = float(np.nanmin(tot)), float(tot[0])
    rows = []
    for (k, x), v, o in zip(plans.items(), tot, op):
        r = {"plan": k, **meta[k], "true_cost": float(v), "rel_to_best_pct": 100 * (v - best) / best,
             "rel_to_xstar_small_pct": 100 * (v - ref) / ref, **capacity(gh, x)}
        if meta[k].get("pred_cost_per_hour") is not None:
            r["nn_err_at_x_pct"] = 100 * (meta[k]["pred_cost_per_hour"] - o / h) / (o / h)
        rows.append(r)
        log(f"   {k:32s} {r['rel_to_xstar_small_pct']:+8.2f}% vs x*_small")
    save_unit(path, "large_eval", rows, {"eval_time_s": time.perf_counter() - t0,
                                         "full_predicted_time_s": predict_time(fit, N, h)})
    aggregate(ctx.rd)


def fit_full_times(rd: str, c: NNTExpConfig) -> dict:
    """log t = a + b log N + d log hours on the solved (status 2) full-model timings; fallback log t ~ log(N*h)."""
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
        else:
            A = np.column_stack([np.ones_like(N), N + H])
            coef = np.linalg.lstsq(A, t, rcond=None)[0]
            fit.update(kind="log_size", a=coef[0], b_size=coef[1])
        fit["rmse_log"] = float(np.sqrt(np.mean((t - A @ coef) ** 2)))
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
                tables.setdefault("decisions", []).extend(d["decisions"])
            elif "table" in d:
                tables.setdefault(d["table"], []).extend(d["rows"])
                if "decision_rows" in d:
                    tables.setdefault("generalisation_dec", []).extend(d["decision_rows"])
    for k, rows in tables.items():
        if not rows:
            continue
        df = pd.DataFrame(rows).drop(columns=["x"], errors="ignore")
        df.to_csv(os.path.join(rd, f"{k}.csv"), index=False)
    try:
        import nnt_plots
        nnt_plots.make_all(rd)
    except Exception as e:
        log(f"plotting failed (data is saved; re-run python nnt_plots.py {rd}): {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny version of everything (minutes)")
    ap.add_argument("--only", type=str, default=None, help="comma separated subset of V,F,D,N,G,T")
    ap.add_argument("--force", action="store_true", help="recompute finished units")
    args = ap.parse_args()
    base, c = ExperimentConfig(), NNTExpConfig()
    if args.quick:
        quick_overrides(c)
    if args.only:
        c.experiments = [s.strip().upper() for s in args.only.split(",")]
    ensure_dir(c.results_dir)
    sys.stdout = Tee(os.path.join(c.results_dir, "log.txt")); sys.stderr = sys.stdout
    with open(os.path.join(c.results_dir, "settings.json"), "w") as f:
        json.dump({"nnt": asdict(c), "base": base.to_dict()}, f, indent=1, default=jsonable)
    t0 = time.perf_counter()
    log(f"=== NN-E (mixed horizons) run {'(QUICK) ' if args.quick else ''}-> {c.results_dir}: "
        f"blocks {c.experiments} ===")
    ctx = Ctx(c, base, args.force)
    blocks = {"V": block_V, "F": block_F, "D": block_D, "N": block_N, "G": block_G, "T": block_T}
    order = [b for b in "VFDNGT" if b in c.experiments]
    for b in order:
        if b != "V" and any(x in order for x in "FDNGT") and not ctx.data:
            try:
                probe_timing(ctx)
            except Exception as e:
                log(f"timing probe failed: {e}")
            for m in SAMPLINGS:
                ctx.dataset(m)
        try:
            blocks[b](ctx)
        except Exception as e:
            log(f"BLOCK {b} FAILED: {e}"); traceback.print_exc()
        aggregate(c.results_dir)
    log(f"=== done in {(time.perf_counter() - t0) / 3600:.2f} h ===")


if __name__ == "__main__":       # required on Windows (multiprocessing uses 'spawn')
    main()
