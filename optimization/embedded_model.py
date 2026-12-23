"""
Two-stage MILP with the second stage replaced by the trained neural network (no extra libraries):

    min  c^T x  +  1/N * sum_w  Qhat_w ,       Qhat_w = y_mean + y_std * NN(x, xi_w)

The ReLU network is written with the standard big-M formulation, using the raw weights/biases.
Because the scenario xi_w is a fixed constant, its whole contribution to the first layer collapses into a
constant bias  c_w = b1 + W1_xi * xi_w ; only the first-stage variables x enter the network as variables.
Bounds on every neuron come from interval arithmetic over x in [0, upper bound]. Neurons that are provably
active / inactive get no binary variable at all.
"""
from __future__ import annotations
import time
import gurobipy as gp
from gurobipy import GRB
import numpy as np

from config import SolverConfig, EmbedConfig
from ml.dataset import Scalers
from ml.network import SurrogateNet
from optimization.model_data import GridParams, ScenarioInputs, R, I


def _embed_one_scenario(m, weights, x_vars, x_ub, scalers: Scalers, xi_scaled, n_x, tag):
    """Adds the network for one scenario. Returns expression of the SCALED network output and #binaries."""
    W1, b1 = weights[0]
    A = W1[:, :n_x] / scalers.x_scale[None, :]                 # acts on unscaled x
    c = b1 + W1[:, n_x:] @ xi_scaled                           # scenario-specific constant bias
    # interval bounds of the first layer (x in [0, ub], ub >= 0)
    lo = c + np.minimum(A, 0) @ x_ub
    hi = c + np.maximum(A, 0) @ x_ub
    n_bin = 0
    # expressions for the pre-activation of layer 1
    pre = [gp.quicksum(A[j, k] * x_vars[k] for k in range(n_x) if A[j, k] != 0.0) + c[j] for j in range(len(c))]
    for layer, (W, b) in enumerate(weights[1:], start=1):
        # activations of previous layer from pre/lo/hi
        acts, a_lo, a_hi = [], [], []
        for j, expr in enumerate(pre):
            if hi[j] <= 0:                                      # always inactive
                acts.append(0.0); a_lo.append(0.0); a_hi.append(0.0)
            elif lo[j] >= 0:                                    # always active -> identity
                acts.append(expr); a_lo.append(lo[j]); a_hi.append(hi[j])
            else:                                               # unstable -> big-M
                z = m.addVar(lb=lo[j], ub=hi[j], name=f"z_{tag}_{layer-1}_{j}")
                a = m.addVar(lb=0.0, ub=hi[j], name=f"a_{tag}_{layer-1}_{j}")
                y = m.addVar(vtype=GRB.BINARY, name=f"y_{tag}_{layer-1}_{j}")
                m.addConstr(z == expr)
                m.addConstr(a >= z)
                m.addConstr(a <= z - lo[j] * (1 - y))
                m.addConstr(a <= hi[j] * y)
                acts.append(a); a_lo.append(0.0); a_hi.append(hi[j]); n_bin += 1
        a_lo, a_hi = np.array(a_lo), np.array(a_hi)
        if layer == len(weights) - 1:                           # output layer (linear, 1 neuron)
            return gp.quicksum(W[0, j] * acts[j] for j in range(len(acts)) if W[0, j] != 0.0) + b[0], n_bin
        lo = b + np.minimum(W, 0) @ a_hi + np.maximum(W, 0) @ a_lo
        hi = b + np.maximum(W, 0) @ a_hi + np.minimum(W, 0) @ a_lo
        pre = [gp.quicksum(W[j, k] * acts[k] for k in range(len(acts)) if W[j, k] != 0.0) + b[j] for j in range(len(b))]
    raise RuntimeError("network needs at least one hidden layer")


def solve_embedded_model(grid: GridParams, sc: ScenarioInputs, model: SurrogateNet, scalers: Scalers,
                         scenario_features: str, solver_cfg: SolverConfig, ecfg: EmbedConfig) -> dict:
    if model.activation != "relu":
        raise ValueError("MILP embedding requires activation='relu'")
    if scalers.y_transform != "none":
        raise ValueError("MILP embedding requires target_transform='none'")
    t0 = time.perf_counter()
    weights = model.export_weights()
    XI = scalers.xi(sc.features(scenario_features))
    n_x = grid.n_x
    ub = grid.x_upper()

    m = gp.Model("embedded_two_stage")
    m.Params.OutputFlag = solver_cfg.output_flag
    m.Params.MIPGap = solver_cfg.mip_gap
    m.Params.TimeLimit = solver_cfg.time_limit
    if solver_cfg.threads:
        m.Params.Threads = solver_cfg.threads
    X = m.addVars(R, I, lb=0.0, ub=[grid.x_ub[r, i] for r in range(R) for i in range(I)], vtype=GRB.INTEGER, name="X")
    XS = m.addVars(R, lb=0.0, ub=list(grid.xs_ub), name="XS")
    x_vars = [X[r, i] for r in range(R) for i in range(I)] + [XS[r] for r in range(R)]

    inv = gp.quicksum(grid.cinv[r, i] * X[r, i] for r in range(R) for i in range(I)) + \
          gp.quicksum(grid.cinv_storage[r] * XS[r] for r in range(R))
    total_bin = 0
    q_exp = gp.LinExpr()
    for n in range(sc.N):
        out, nb = _embed_one_scenario(m, weights, x_vars, ub, scalers, XI[n], n_x, f"w{n}")
        total_bin += nb
        Q = m.addVar(lb=0.0 if ecfg.nonnegative_surrogate else -GRB.INFINITY, name=f"Qhat_{n}")
        m.addConstr(Q == scalers.y_mean + scalers.y_std * out)
        q_exp += (1.0 / sc.N) * Q
    m.setObjective(inv + q_exp, GRB.MINIMIZE)
    m.update()
    build_time = time.perf_counter() - t0
    m.optimize()

    res = {"build_time": build_time, "solve_time": m.Runtime, "status": m.Status, "n_vars": m.NumVars,
           "n_binaries": m.NumBinVars, "n_constrs": m.NumConstrs}
    if m.SolCount > 0:
        x = np.array([v.X for v in x_vars])
        x[: R * I] = np.rint(x[: R * I])
        res.update(surrogate_objective=m.ObjVal, mip_gap=m.MIPGap, x=x, investment_cost=grid.invest_cost(x))
    else:
        res.update(surrogate_objective=float("nan"), x=None)
    m.dispose()
    return res
