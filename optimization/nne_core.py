"""
Building blocks for the NN-E experiments (re-uses the existing second-stage / full-model code):

  * grids and scenarios for an arbitrary horizon in HOURS, cutting long scenarios into 2-day windows
  * plan sampling: uniform in [0, ub] and margin sampling around a centre plan
  * sparse data generation: every plan is solved on its own random list of windows (parallel over windows)
  * LP relaxation of the extensive form (centre for margin sampling)
  * embedded model with ONE copy of the NN-E cost network Phi_E
  * exact true cost of plans for any scenario set and horizon
"""
from __future__ import annotations
import math, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import List, Optional
import gurobipy as gp
from gurobipy import GRB
import numpy as np
from scipy.stats import qmc

from config import GridConfig, SolverConfig
from optimization.model_data import build_grid_params, GridParams, ScenarioInputs, R, I
from optimization.second_stage import add_scenario_block
from optimization.data_generation import solve_second_stage_table, _solve_scenario_column
from optimization.embedded_model import _embed_one_scenario


# ================================================================================================ grid & scenarios
def make_grid(gcfg: GridConfig, hours: int) -> GridParams:
    """Grid for a horizon of `hours`; investment costs are scaled to exactly that horizon (hours / 8760)."""
    g = build_grid_params(gcfg, 1, hours)
    f = hours / 24.0
    return replace(g, n_days=hours / 24.0, cinv=g.cinv * f, cinv_storage=g.cinv_storage * f)


def gen_raw(gen, n_scen: int, hours: int, extremity: float, seed: int) -> np.ndarray:
    """[n_scen, hours, 5] scenarios of `hours` hours from the existing generator."""
    old = gen.cfg.debug_horizon_hours
    gen.cfg.debug_horizon_hours = hours
    try:
        s = gen.generate(n_scenarios=n_scen, n_days=int(math.ceil(hours / 24)), extremity=extremity, seed=seed)
    finally:
        gen.cfg.debug_horizon_hours = old
    return s.raw[:, :hours]


def cut_windows(raw: np.ndarray, window_h: int) -> np.ndarray:
    """[N, T, 5] -> [N * T/window_h, window_h, 5]  (consecutive windows, scenario-major)."""
    N, T, k = raw.shape
    if T % window_h:
        raise ValueError(f"horizon {T} h is not a multiple of the window length {window_h} h")
    return raw.reshape(N, T // window_h, window_h, k).reshape(-1, window_h, k)


def inputs(raw: np.ndarray, grid: GridParams, var_order) -> ScenarioInputs:
    return ScenarioInputs(raw, grid, var_order)


# ================================================================================================ sampling
def sample_uniform(grid: GridParams, n: int, seed: int) -> np.ndarray:
    ub = grid.x_upper()
    x = ub[None, :] * qmc.LatinHypercube(d=len(ub), seed=seed).random(n)
    x[:, : R * I] = np.rint(x[:, : R * I])
    return x


def margin_box(grid: GridParams, centre: np.ndarray, factor: float, add: float, zero_frac: float) -> np.ndarray:
    """hi_j = min(ub_j, max(factor * c_j + add, zero_frac * ub_j)); lower bound 0."""
    ub = grid.x_upper()
    hi = np.minimum(ub, np.maximum(factor * np.maximum(centre, 0) + add, zero_frac * ub))
    hi[: R * I] = np.ceil(hi[: R * I])
    return hi


def sample_margin(grid: GridParams, centre: np.ndarray, n: int, seed: int, factor=2.0, add=2.0,
                  zero_frac=0.5, zero_prob=0.3, bound_prob=0.0) -> np.ndarray:
    """Latin hypercube in [0, hi]. Variables that are 0 at the centre are set to exactly 0 with prob zero_prob;
    variables at their upper bound at the centre are set to that bound with prob bound_prob."""
    ub = grid.x_upper()
    hi = margin_box(grid, centre, factor, add, zero_frac)
    x = hi[None, :] * qmc.LatinHypercube(d=len(hi), seed=seed).random(n)
    rng = np.random.default_rng(seed + 20_000)
    zero = np.where(centre <= 1e-9)[0]
    x[:, zero] *= rng.random((n, len(zero))) >= zero_prob
    if bound_prob > 0:
        at_ub = np.where(centre >= ub - 1e-6)[0]
        x[:, at_ub] = np.where(rng.random((n, len(at_ub))) < bound_prob, ub[at_ub][None, :], x[:, at_ub])
    x[:, : R * I] = np.rint(x[:, : R * I])
    return x


def draw_window_lists(n_plans: int, n_pool: int, seed: int, k_min: int, k_max: int,
                      big_frac: float, k_big: int) -> List[np.ndarray]:
    """Random window list per plan: |W_s| ~ U{k_min..k_max}, a fraction big_frac of the plans gets k_big windows."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_plans):
        k = k_big if rng.random() < big_frac else int(rng.integers(k_min, k_max + 1))
        out.append(np.sort(rng.choice(n_pool, size=min(k, n_pool), replace=False)))
    return out


# ================================================================================================ sparse data
def solve_sparse(grid_w: GridParams, sc_w: ScenarioInputs, X: np.ndarray, lists: List[np.ndarray],
                 solver_cfg: SolverConfig):
    """Solves Q(x_s, window n) for n in lists[s]. Parallel over windows (model built once per window).
    Returns W [S, Kmax] (-1 padded), Q [S, Kmax], lens [S]."""
    S = len(X)
    by_window = {}
    for s, ws in enumerate(lists):
        for n in ws:
            by_window.setdefault(int(n), []).append(s)
    jobs, keys = [], []
    for n, plans in sorted(by_window.items()):
        jobs.append((grid_w, sc_w.subset([n]), solver_cfg, X[plans]))
        keys.append((n, plans))
    if solver_cfg.n_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=solver_cfg.n_workers) as ex:
            cols = list(ex.map(_solve_scenario_column, jobs, chunksize=max(1, len(jobs) // (8 * solver_cfg.n_workers))))
    else:
        cols = [_solve_scenario_column(j) for j in jobs]
    lens = np.array([len(l) for l in lists])
    W = np.full((S, lens.max()), -1, dtype=np.int64)
    Q = np.full((S, lens.max()), np.nan)
    pos = {(s, int(n)): j for s, ws in enumerate(lists) for j, n in enumerate(ws)}
    for (n, plans), q in zip(keys, cols):
        for s, v in zip(plans, q):
            j = pos[(s, n)]
            W[s, j], Q[s, j] = n, v
    return W, Q, lens


# ================================================================================================ full model variants
def _build_extensive(grid: GridParams, sc: ScenarioInputs, solver_cfg: SolverConfig, relax: bool):
    m = gp.Model("full_lp" if relax else "full")
    m.Params.OutputFlag = solver_cfg.output_flag
    m.Params.MIPGap = solver_cfg.mip_gap
    m.Params.TimeLimit = solver_cfg.time_limit
    if solver_cfg.threads:
        m.Params.Threads = solver_cfg.threads
    vt = GRB.CONTINUOUS if relax else GRB.INTEGER
    X = m.addVars(R, I, lb=0.0, ub=[grid.x_ub[r, i] for r in range(R) for i in range(I)], vtype=vt, name="X")
    XS = m.addVars(R, lb=0.0, ub=list(grid.xs_ub), name="XS")
    X_tot = [[X[r, i] + float(grid.existing[r, i]) for i in range(I)] for r in range(R)]
    XS_tot = [XS[r] + float(grid.existing_storage[r]) for r in range(R)]
    inv = gp.quicksum(grid.cinv[r, i] * X[r, i] for r in range(R) for i in range(I)) + \
        gp.quicksum(grid.cinv_storage[r] * XS[r] for r in range(R))
    op = gp.LinExpr()
    for n in range(sc.N):
        op += (1.0 / sc.N) * add_scenario_block(m, grid, sc, n, X_tot, XS_tot, f"w{n}")
    m.setObjective(inv + op, GRB.MINIMIZE)
    m.update()
    if relax:                        # commitment (and start-ups) continuous as well
        for v in m.getVars():
            if v.VType != GRB.CONTINUOUS:
                v.VType = GRB.CONTINUOUS
        m.update()
    return m, X, XS


def solve_extensive(grid: GridParams, sc: ScenarioInputs, solver_cfg: SolverConfig, relax: bool = False) -> dict:
    """Extensive form (relax=True: LP relaxation of ALL integer variables). Never raises: errors are reported."""
    t0 = time.perf_counter()
    out = {"relaxed": relax, "N": sc.N, "hours": sc.T}
    try:
        m, X, XS = _build_extensive(grid, sc, solver_cfg, relax)
        out["build_time"] = time.perf_counter() - t0
        out.update(n_vars=m.NumVars, n_int_vars=m.NumIntVars, n_constrs=m.NumConstrs)
        m.optimize()
        out.update(solve_time=m.Runtime, status=m.Status)
        if m.SolCount > 0:
            x = np.array([X[r, i].X for r in range(R) for i in range(I)] + [XS[r].X for r in range(R)])
            x[: R * I] = np.rint(x[: R * I]) if not relax else x[: R * I]
            out.update(objective=m.ObjVal, best_bound=m.ObjBound,
                       mip_gap=0.0 if relax else m.MIPGap, x=x)
        else:
            out.update(objective=float("nan"), x=None)
        m.dispose()
    except gp.GurobiError as e:
        out.update(error=str(e), status=-1, solve_time=float("nan"), x=None, objective=float("nan"))
    out["wall_time"] = time.perf_counter() - t0
    return out


# ================================================================================================ embedded NN-E model
class _XScale:                                           # minimal object with the attribute _embed_one_scenario needs
    def __init__(self, s): self.x_scale = s


def solve_embedded_nne(grid: GridParams, n_windows_per_horizon: float, model, scalers, lam: np.ndarray,
                       solver_cfg: SolverConfig, box_ub: Optional[np.ndarray] = None) -> dict:
    """min inv(x) + (T / window_h) * [y_mean + y_std * Phi_E(x/ub, lam)]  -- ONE copy of Phi_E."""
    t0 = time.perf_counter()
    ub = grid.x_upper() if box_ub is None else np.asarray(box_ub, float)
    m = gp.Model("embedded_nne")
    m.Params.OutputFlag = solver_cfg.output_flag
    m.Params.MIPGap = solver_cfg.mip_gap
    m.Params.TimeLimit = solver_cfg.time_limit
    if solver_cfg.threads:
        m.Params.Threads = solver_cfg.threads
    X = m.addVars(R, I, lb=0.0, ub=[ub[r * I + i] for r in range(R) for i in range(I)], vtype=GRB.INTEGER, name="X")
    XS = m.addVars(R, lb=0.0, ub=list(ub[R * I:]), name="XS")
    xv = [X[r, i] for r in range(R) for i in range(I)] + [XS[r] for r in range(R)]
    inv = gp.quicksum(grid.cinv[r, i] * X[r, i] for r in range(R) for i in range(I)) + \
        gp.quicksum(grid.cinv_storage[r] * XS[r] for r in range(R))
    out_expr, n_bin = _embed_one_scenario(m, model.export_phi_weights(), xv, ub, _XScale(scalers.x_scale),
                                          np.asarray(lam, float), grid.n_x, "nne")
    Qw = m.addVar(lb=0.0, name="Qhat_window")             # predicted mean cost of ONE window (>= 0 like the truth)
    m.addConstr(Qw == scalers.y_mean + scalers.y_std * out_expr)
    m.setObjective(inv + n_windows_per_horizon * Qw, GRB.MINIMIZE)
    m.update()
    build = time.perf_counter() - t0
    m.optimize()
    res = {"build_time": build, "solve_time": m.Runtime, "status": m.Status, "n_vars": m.NumVars,
           "n_binaries": m.NumBinVars, "n_constrs": m.NumConstrs, "n_unstable_neurons": n_bin}
    if m.SolCount > 0:
        x = np.array([v.X for v in xv])
        x[: R * I] = np.rint(x[: R * I])
        res.update(surrogate_objective=m.ObjVal, mip_gap=m.MIPGap, x=x, pred_window_cost=Qw.X)
    else:
        res.update(surrogate_objective=float("nan"), mip_gap=float("nan"), x=None)
    m.dispose()
    return res


# ================================================================================================ exact evaluation
def true_cost(grid: GridParams, sc: ScenarioInputs, X: np.ndarray, solver_cfg: SolverConfig):
    """Exact cost of plans X on scenario set sc with horizon grid.T. Returns (total = inv + mean op, mean op, Q table)."""
    X = np.atleast_2d(np.asarray(X, float))
    Q = solve_second_stage_table(grid, sc, X, solver_cfg)
    op = np.nanmean(Q, axis=1)
    inv = np.array([grid.invest_cost(x) for x in X])
    return inv + op, op, Q
