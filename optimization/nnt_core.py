"""
Building blocks for the NN-E experiments with mixed horizons (nnt_experiments.py).

  * scenario sets of any horizon (hours), with their starting months
  * narrow margin box around a centre plan + Latin-hypercube sampling inside a box
  * stage-2 data generation: every (plan, scenario) is solved separately; the time limit scales with the horizon;
    the final MIP gap and solve time of every solve are stored
  * embedded model with ONE copy of Phi_E; the summary and T are constants; optional box [lb, ub] for x
Re-uses make_grid / solve_extensive / true_cost of nne_core.py and the second-stage model of second_stage.py.
"""
from __future__ import annotations
import math, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from typing import Dict, List, Optional, Tuple
import gurobipy as gp
from gurobipy import GRB
import numpy as np
from scipy.stats import qmc

from config import SolverConfig
from optimization.model_data import GridParams, ScenarioInputs, R, I, TECHS, UNIT_MW
from optimization.second_stage import SecondStageSolver
from optimization.nne_core import make_grid, solve_extensive, true_cost          # noqa: F401  (re-exported)


# ================================================================================================ scenarios
def gen_set(gen, n_scen: int, hours: int, extremity: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """n_scen scenarios of `hours` hours -> raw [n, hours, 5] and starting month [n].
    Months are assigned round-robin by the generator (n = 12 -> every month exactly once)."""
    old = gen.cfg.debug_horizon_hours
    gen.cfg.debug_horizon_hours = hours
    try:
        s = gen.generate(n_scenarios=n_scen, n_days=int(math.ceil(hours / 24)), extremity=extremity, seed=seed)
    finally:
        gen.cfg.debug_horizon_hours = old
    return s.raw[:, :hours], np.asarray(s.months, int)


def stage2_cfg(base: SolverConfig, hours: int, base_limit: float, cap: float) -> SolverConfig:
    """Stage-2 time limit base_limit * hours/48, at most cap."""
    return replace(base, stage2_time_limit=float(min(cap, base_limit * hours / 48.0)))


# ================================================================================================ sampling
def min_widths(grid: GridParams, renew_mw: float, thermal_units: float, storage_mwh: float) -> np.ndarray:
    """Minimum half-width a_j of the narrow box per variable (in units of the variable)."""
    a = np.zeros((R, I))
    for i, t in enumerate(TECHS):
        if t in ("wind", "solar"):
            a[:, i] = math.ceil(renew_mw / UNIT_MW[i])
        elif t == "nuclear":
            a[:, i] = 1.0
        else:
            a[:, i] = thermal_units
    return np.concatenate([a.ravel(), np.full(R, storage_mwh)])


def narrow_box(grid: GridParams, centre: np.ndarray, frac: float, a: np.ndarray):
    """lo = max(0, c - delta), hi = min(ub, c + delta), delta = max(frac * c, a). Generator counts: integer bounds."""
    ub = grid.x_upper()
    c = np.clip(np.asarray(centre, float), 0.0, ub)
    delta = np.maximum(frac * c, a)
    lo, hi = np.maximum(0.0, c - delta), np.minimum(ub, c + delta)
    lo[: R * I], hi[: R * I] = np.ceil(lo[: R * I] - 1e-9), np.floor(hi[: R * I] + 1e-9)
    hi = np.maximum(hi, lo)
    return lo, hi


def sample_box(lo: np.ndarray, hi: np.ndarray, n: int, seed: int, zero_mask: Optional[np.ndarray] = None,
               zero_prob: float = 0.0) -> np.ndarray:
    """Latin hypercube in [lo, hi]; variables in zero_mask are set to exactly 0 with probability zero_prob."""
    u = qmc.LatinHypercube(d=len(lo), seed=seed).random(n)
    x = lo[None, :] + (hi - lo)[None, :] * u
    if zero_mask is not None and zero_prob > 0:
        rng = np.random.default_rng(seed + 20_000)
        z = np.where(zero_mask)[0]
        x[:, z] *= rng.random((n, len(z))) >= zero_prob
    x[:, : R * I] = np.rint(x[:, : R * I])
    return np.clip(x, lo[None, :] * (x > 0), hi[None, :])


# ================================================================================================ stage-2 solves
def _solve_job(args):
    """Worker: ONE scenario, several plans (model built once). Returns (job id, cost, gap, runtime) arrays."""
    jid, grid, sc_single, solver_cfg, X = args
    s = SecondStageSolver(grid, sc_single, 0, solver_cfg)
    q, gap, rt = [], [], []
    for x in X:
        q.append(s.solve(x))
        gap.append(s.m.MIPGap if s.m.SolCount > 0 and s.m.IsMIP else (0.0 if s.m.SolCount > 0 else np.nan))
        rt.append(s.m.Runtime)
    s.m.dispose()
    return jid, np.array(q), np.array(gap), np.array(rt)


def solve_assignments(X: np.ndarray, T_plan: np.ndarray, idx: np.ndarray, grids: Dict[int, GridParams],
                      pools: Dict[int, ScenarioInputs], cfgs: Dict[int, SolverConfig], n_workers: int, log=print,
                      label: str = ""):
    """Solves Q_T(x_s, pool_T[idx[s, j]]) for all valid (s, j). Long horizons first (load balancing).
    Returns Q, GAP, RT with the shape of idx (NaN where idx = -1)."""
    S, K = idx.shape
    by_job: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for s in range(S):
        for j in range(K):
            if idx[s, j] >= 0:
                by_job.setdefault((int(T_plan[s]), int(idx[s, j])), []).append((s, j))
    keys = sorted(by_job, key=lambda k: (-k[0], k[1]))
    jobs = [(n, grids[T], pools[T].subset([sid]), cfgs[T], X[[s for s, _ in by_job[(T, sid)]]])
            for n, (T, sid) in enumerate(keys)]
    Q, GAP, RT = (np.full((S, K), np.nan) for _ in range(3))
    n_solves = sum(len(v) for v in by_job.values())
    t0, done, next_report = time.perf_counter(), 0, 0.1

    def store(res):
        nonlocal done, next_report
        jid, q, g, r = res
        for (s, j), qq, gg, rr in zip(by_job[keys[jid]], q, g, r):
            Q[s, j], GAP[s, j], RT[s, j] = qq, gg, rr
        done += len(q)
        if done / n_solves >= next_report:
            el = time.perf_counter() - t0
            log(f"   [{label}] {done:,}/{n_solves:,} solves ({100 * done / n_solves:.0f} %), {el / 60:.1f} min, "
                f"~{el / done * (n_solves - done) / 60:.0f} min left")
            next_report += 0.1

    if n_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_solve_job, j) for j in jobs]
            for f in as_completed(futs):
                store(f.result())
    else:
        for j in jobs:
            store(_solve_job(j))
    return Q, GAP, RT


# ================================================================================================ embedding
def embed_relu(m: gp.Model, weights, x_vars, x_lb: np.ndarray, x_ub: np.ndarray, x_scale: np.ndarray,
               const_in: np.ndarray, n_x: int, tag: str):
    """ReLU network with input [x / x_scale | const_in]; x in [x_lb, x_ub]. Big-M (Fischetti & Jo, 2018) with
    interval bounds; provably active / inactive neurons get no binary. Returns (output expression, #binaries)."""
    W1, b1 = weights[0]
    A = W1[:, :n_x] / x_scale[None, :]
    c = b1 + W1[:, n_x:] @ const_in
    lo = c + np.minimum(A, 0) @ x_ub + np.maximum(A, 0) @ x_lb
    hi = c + np.maximum(A, 0) @ x_ub + np.minimum(A, 0) @ x_lb
    pre = [gp.quicksum(A[j, k] * x_vars[k] for k in range(n_x) if A[j, k] != 0.0) + c[j] for j in range(len(c))]
    n_bin = 0
    for layer, (W, b) in enumerate(weights[1:], start=1):
        acts, a_lo, a_hi = [], [], []
        for j, expr in enumerate(pre):
            if hi[j] <= 0:
                acts.append(0.0); a_lo.append(0.0); a_hi.append(0.0)
            elif lo[j] >= 0:
                acts.append(expr); a_lo.append(lo[j]); a_hi.append(hi[j])
            else:
                z = m.addVar(lb=lo[j], ub=hi[j], name=f"z_{tag}_{layer - 1}_{j}")
                a = m.addVar(lb=0.0, ub=hi[j], name=f"a_{tag}_{layer - 1}_{j}")
                y = m.addVar(vtype=GRB.BINARY, name=f"y_{tag}_{layer - 1}_{j}")
                m.addConstr(z == expr)
                m.addConstr(a >= z)
                m.addConstr(a <= z - lo[j] * (1 - y))
                m.addConstr(a <= hi[j] * y)
                acts.append(a); a_lo.append(0.0); a_hi.append(hi[j]); n_bin += 1
        a_lo, a_hi = np.array(a_lo), np.array(a_hi)
        if layer == len(weights) - 1:
            return gp.quicksum(W[0, j] * acts[j] for j in range(len(acts)) if W[0, j] != 0.0) + b[0], n_bin
        lo = b + np.minimum(W, 0) @ a_hi + np.maximum(W, 0) @ a_lo
        hi = b + np.maximum(W, 0) @ a_hi + np.minimum(W, 0) @ a_lo
        pre = [gp.quicksum(W[j, k] * acts[k] for k in range(len(acts)) if W[j, k] != 0.0) + b[j] for j in range(len(b))]
    raise RuntimeError("network needs at least one hidden layer")


def solve_embedded(grid: GridParams, model, sc, F_set: np.ndarray, hours: int, solver_cfg: SolverConfig,
                   lb: Optional[np.ndarray] = None, ub: Optional[np.ndarray] = None) -> dict:
    """min inv_T(x) + T * q_hat,  q_hat = y_mean + y_std * Phi_E(x/x_ub, s(Xi), T/T_max) >= 0,  x in [lb, ub]."""
    t0 = time.perf_counter()
    ub = grid.x_upper() if ub is None else np.asarray(ub, float)
    lb = np.zeros_like(ub) if lb is None else np.asarray(lb, float)
    m = gp.Model("embedded_nnt")
    m.Params.OutputFlag = solver_cfg.output_flag
    m.Params.MIPGap = solver_cfg.mip_gap
    m.Params.TimeLimit = solver_cfg.time_limit
    if solver_cfg.threads:
        m.Params.Threads = solver_cfg.threads
    X = m.addVars(R, I, lb=[lb[r * I + i] for r in range(R) for i in range(I)],
                  ub=[ub[r * I + i] for r in range(R) for i in range(I)], vtype=GRB.INTEGER, name="X")
    XS = m.addVars(R, lb=list(lb[R * I:]), ub=list(ub[R * I:]), name="XS")
    xv = [X[r, i] for r in range(R) for i in range(I)] + [XS[r] for r in range(R)]
    inv = gp.quicksum(grid.cinv[r, i] * X[r, i] for r in range(R) for i in range(I)) + \
        gp.quicksum(grid.cinv_storage[r] * XS[r] for r in range(R))
    out, n_bin = embed_relu(m, model.export_weights(), xv, lb, ub, sc.x_scale, sc.constant_part(F_set, hours),
                            grid.n_x, "nnt")
    qh = m.addVar(lb=0.0, name="qhat_per_hour")
    m.addConstr(qh == sc.y_mean + sc.y_std * out)
    m.setObjective(inv + hours * qh, GRB.MINIMIZE)
    m.update()
    build = time.perf_counter() - t0
    m.optimize()
    res = {"build_time": build, "solve_time": m.Runtime, "status": m.Status, "n_vars": m.NumVars,
           "n_binaries": m.NumBinVars, "n_constrs": m.NumConstrs, "n_unstable_neurons": n_bin}
    if m.SolCount > 0:
        x = np.array([v.X for v in xv])
        x[: R * I] = np.rint(x[: R * I])
        res.update(surrogate_objective=m.ObjVal, mip_gap=m.MIPGap, x=x, pred_cost_per_hour=qh.X)
    else:
        res.update(surrogate_objective=float("nan"), mip_gap=float("nan"), x=None)
    m.dispose()
    return res
