"""
Second-stage (operational) model.

`add_scenario_block` adds ALL second-stage variables/constraints (2)-(14) of one scenario to a Gurobi model and
returns the operating-cost expression. The total installed capacity is passed in as expressions, so the SAME code
is used for
   * the second-stage problem with x fixed (this file, `SecondStageSolver`)  -> NN training data
   * the extensive form with x as decision variables (full_model.py)

Time is one continuous horizon of T = 24*n_days hours (no typical days); storage level, commitment and
min-up/down windows wrap around cyclically over the horizon.
"""
from __future__ import annotations
import gurobipy as gp
from gurobipy import GRB
import numpy as np

from config import SolverConfig
from optimization.model_data import (GridParams, ScenarioInputs, R, I, DISP_IDX, WIND, SOLAR, TECHS)


def add_scenario_block(m: gp.Model, grid: GridParams, sc: ScenarioInputs, n: int, X_tot, XS_tot, tag: str):
    """X_tot[r][i] / XS_tot[r]: LinExpr, Var or float = total number of generators / storage MWh (existing + new)."""
    T = grid.T
    Tr = range(T)
    disp = DISP_IDX
    cost = gp.LinExpr()
    sfx = f"{tag}"

    # ---------------------------------------------------------------- variables
    q = m.addVars(R, I, T, lb=0.0, name=f"q_{sfx}")
    u = m.addVars(R, disp, T, lb=0.0, vtype=GRB.INTEGER, name=f"u_{sfx}")
    stype = GRB.INTEGER if grid.integer_startups else GRB.CONTINUOUS
    SU = m.addVars(R, disp, T, lb=0.0, vtype=stype, name=f"SU_{sfx}")
    SD = m.addVars(R, disp, T, lb=0.0, vtype=stype, name=f"SD_{sfx}")
    nl = len(grid.lines)
    f = m.addVars(nl, T, lb=[-l[2] for l in grid.lines for _ in Tr], ub=[l[2] for l in grid.lines for _ in Tr], name=f"f_{sfx}")
    K = len(grid.import_cap)
    imp = m.addVars(K, T, lb=0.0, ub=[grid.import_cap[k] for k in range(K) for _ in Tr], name=f"m_{sfx}")
    e = m.addVars(R, T, lb=0.0, name=f"e_{sfx}")
    ch = m.addVars(R, T, lb=0.0, ub=[grid.p_ch[r] for r in range(R) for _ in Tr], name=f"ch_{sfx}")
    dis = m.addVars(R, T, lb=0.0, ub=[grid.p_dis[r] for r in range(R) for _ in Tr], name=f"dis_{sfx}")
    LS = m.addVars(R, T, lb=0.0, name=f"LS_{sfx}")
    RS = m.addVar(lb=0.0, name=f"RSshort_{sfx}")          # renewable-share shortfall (keeps stage 2 feasible for any x)

    for r in range(R):
        for t in Tr:
            tp = (t - 1) % T                               # cyclic previous hour
            # (2) dispatchable generation
            for i in disp:
                m.addConstr(q[r, i, t] <= grid.unit_mw[i] * u[r, i, t])
                m.addConstr(u[r, i, t] <= X_tot[r][i])
                # (5) commitment
                m.addConstr(u[r, i, t] - u[r, i, tp] == SU[r, i, t] - SD[r, i, t])
                # (6) min up   (7) min down  (window capped at T)
                w_up = min(int(grid.min_up[i]), T)
                w_dn = min(int(grid.min_down[i]), T)
                if w_up > 1:
                    m.addConstr(gp.quicksum(SU[r, i, (t - k) % T] for k in range(w_up)) <= u[r, i, t])
                if w_dn > 1:
                    m.addConstr(gp.quicksum(SD[r, i, (t - k) % T] for k in range(w_dn)) <= X_tot[r][i] - u[r, i, t])
                # (8) optional ramping
                if grid.use_ramping:
                    lim = grid.ramp[i] * grid.unit_mw[i] * X_tot[r][i]
                    m.addConstr(q[r, i, t] - q[r, i, tp] <= lim)
                    m.addConstr(q[r, i, tp] - q[r, i, t] <= lim)
                cost += grid.cop[i] * q[r, i, t] + grid.csu[i] * SU[r, i, t]
            # (3) wind  (4) solar
            m.addConstr(q[r, WIND, t] <= grid.unit_mw[WIND] * sc.wind_af[n, t, r] * X_tot[r][WIND])
            m.addConstr(q[r, SOLAR, t] <= grid.unit_mw[SOLAR] * sc.solar_af[n, t, r] * X_tot[r][SOLAR])
            cost += grid.cop[WIND] * q[r, WIND, t] + grid.cop[SOLAR] * q[r, SOLAR, t]
            # (9)-(10) storage (level cyclic over the horizon)
            m.addConstr(e[r, t] == e[r, tp] + grid.eta_ch * ch[r, t] - dis[r, t] / grid.eta_dis)
            m.addConstr(e[r, t] <= XS_tot[r])
            # (11) regional balance
            inflow = gp.LinExpr()
            for l, (a, b, _) in enumerate(grid.lines):
                if b == r:
                    inflow += f[l, t]
                if a == r:
                    inflow -= f[l, t]
            for k, reg in grid.import_region.items():
                if reg == r:
                    inflow += imp[k, t]
            m.addConstr(gp.quicksum(q[r, i, t] for i in range(I)) + dis[r, t] - ch[r, t] + inflow + LS[r, t]
                        == float(sc.demand[n, t, r]))
            cost += grid.c_ls * LS[r, t]
    for k in range(K):
        for t in Tr:
            cost += float(sc.price[n, t, k]) * imp[k, t]

    # (14) renewable share
    m.addConstr(gp.quicksum(q[r, i, t] for r in range(R) for i in (WIND, SOLAR) for t in Tr) + RS
                >= grid.rho * float(sc.demand[n].sum()))
    cost += grid.c_rs * RS
    return cost


# ====================================================================================== fixed-x solver
def _apply_solver_params(m: gp.Model, s: SolverConfig, gap: float, tl: float, threads: int):
    m.Params.OutputFlag = s.output_flag
    m.Params.MIPGap = gap
    m.Params.TimeLimit = tl
    if threads:
        m.Params.Threads = threads


class SecondStageSolver:
    """Persistent model of ONE scenario with x as fixed variables; call `solve(x)` repeatedly with new plans."""

    def __init__(self, grid: GridParams, sc: ScenarioInputs, n: int, solver_cfg: SolverConfig):
        self.grid = grid
        self.m = gp.Model(f"stage2_{n}")
        _apply_solver_params(self.m, solver_cfg, solver_cfg.stage2_mip_gap, solver_cfg.stage2_time_limit, 1)
        self.Xv = self.m.addVars(R, I, lb=0.0, ub=GRB.INFINITY, name="Xnew")
        self.XSv = self.m.addVars(R, lb=0.0, ub=GRB.INFINITY, name="XSnew")
        X_tot = [[self.Xv[r, i] + float(grid.existing[r, i]) for i in range(I)] for r in range(R)]
        XS_tot = [self.XSv[r] + float(grid.existing_storage[r]) for r in range(R)]
        self.cost = add_scenario_block(self.m, grid, sc, n, X_tot, XS_tot, "s")
        self.m.setObjective(self.cost, GRB.MINIMIZE)
        self.m.update()

    def solve(self, x: np.ndarray) -> float:
        X, XS = self.grid.split_x(x)
        for r in range(R):
            for i in range(I):
                self.Xv[r, i].LB = self.Xv[r, i].UB = float(X[r, i])
            self.XSv[r].LB = self.XSv[r].UB = float(XS[r])
        self.m.optimize()
        if self.m.SolCount == 0:
            return float("nan")
        return float(self.m.ObjVal)


def evaluate_true_cost(grid: GridParams, sc: ScenarioInputs, x: np.ndarray, solver_cfg: SolverConfig) -> float:
    """Expected second-stage cost (1/N sum_w Q(x, w)) of a given plan, solved exactly with the real model."""
    vals = []
    for n in range(sc.N):
        s = SecondStageSolver(grid, sc, n, solver_cfg)
        vals.append(s.solve(x))
        s.m.dispose()
    return float(np.mean(vals))
