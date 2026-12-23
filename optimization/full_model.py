"""Full two-stage model in extensive form (all scenarios explicit, probability 1/N each)."""
from __future__ import annotations
import time
import gurobipy as gp
from gurobipy import GRB
import numpy as np

from config import SolverConfig
from optimization.model_data import GridParams, ScenarioInputs, R, I
from optimization.second_stage import add_scenario_block


def solve_full_model(grid: GridParams, sc: ScenarioInputs, solver_cfg: SolverConfig) -> dict:
    t0 = time.perf_counter()
    m = gp.Model("full_extensive_form")
    m.Params.OutputFlag = solver_cfg.output_flag
    m.Params.MIPGap = solver_cfg.mip_gap
    m.Params.TimeLimit = solver_cfg.time_limit
    if solver_cfg.threads:
        m.Params.Threads = solver_cfg.threads

    X = m.addVars(R, I, lb=0.0, ub=[grid.x_ub[r, i] for r in range(R) for i in range(I)], vtype=GRB.INTEGER, name="X")
    XS = m.addVars(R, lb=0.0, ub=list(grid.xs_ub), name="XS")          # continuous MWh
    X_tot = [[X[r, i] + float(grid.existing[r, i]) for i in range(I)] for r in range(R)]
    XS_tot = [XS[r] + float(grid.existing_storage[r]) for r in range(R)]

    inv = gp.quicksum(grid.cinv[r, i] * X[r, i] for r in range(R) for i in range(I)) + \
          gp.quicksum(grid.cinv_storage[r] * XS[r] for r in range(R))
    exp_op = gp.LinExpr()
    for n in range(sc.N):
        exp_op += (1.0 / sc.N) * add_scenario_block(m, grid, sc, n, X_tot, XS_tot, f"w{n}")   # pi_w = 1/N
    m.setObjective(inv + exp_op, GRB.MINIMIZE)
    m.update()
    build_time = time.perf_counter() - t0
    m.optimize()

    out = {"build_time": build_time, "solve_time": m.Runtime, "status": m.Status,
           "n_vars": m.NumVars, "n_int_vars": m.NumIntVars, "n_constrs": m.NumConstrs}
    if m.SolCount > 0:
        x = np.array([X[r, i].X for r in range(R) for i in range(I)] + [XS[r].X for r in range(R)])
        x[: R * I] = np.rint(x[: R * I])
        out.update(objective=m.ObjVal, best_bound=m.ObjBound, mip_gap=m.MIPGap, x=x,
                   investment_cost=grid.invest_cost(x), expected_operating_cost=m.ObjVal - grid.invest_cost(x))
    else:
        out.update(objective=float("nan"), x=None)
    m.dispose()
    return out
