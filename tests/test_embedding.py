"""Checks that the big-M embedding reproduces the PyTorch network exactly for a fixed plan x.
Run:  python -m tests.test_embedding"""
import numpy as np, gurobipy as gp
from gurobipy import GRB
from tests.test_smoke import tiny_config
from scenarios.generator import ScenarioGenerator
from optimization.model_data import build_grid_params, ScenarioInputs
from optimization.data_generation import sample_plans
from optimization.embedded_model import _embed_one_scenario
from ml.dataset import make_split
from ml.train import train_network, predict_table
import numpy as np


def main():
    c = tiny_config("embtest")
    gen = ScenarioGenerator(c.scenario, "results_smoke/cache")
    s = gen.generate()
    g = build_grid_params(c.grid, 1, c.scenario.horizon)
    sc = ScenarioInputs(s.raw, g, c.scenario.variables)
    X = sample_plans(g, 30, "lhs", 5)
    Q = np.random.default_rng(0).random((30, sc.N)) * 1e6                # random targets: we only test the embedding
    XI = sc.features("raw")
    sp = make_split(X, Q, XI, g.x_upper(), c.nn)
    c.nn.epochs = 20
    model, _ = train_network(sp, c.nn, verbose=False)
    pred = predict_table(model, sp.scalers, X[:5], XI)
    W = model.export_weights()
    XIs = sp.scalers.xi(XI)
    worst = 0.0
    for i in range(5):
        for n in range(sc.N):
            m = gp.Model(); m.Params.OutputFlag = 0
            xv = [m.addVar(lb=v, ub=v) for v in X[i]]
            out, _ = _embed_one_scenario(m, W, xv, g.x_upper(), sp.scalers, XIs[n], g.n_x, "t")
            o = m.addVar(lb=-GRB.INFINITY); m.addConstr(o == out); m.setObjective(o, GRB.MINIMIZE); m.optimize()
            q = sp.scalers.y_inv(o.X)
            worst = max(worst, abs(q - pred[i, n]) / max(abs(pred[i, n]), 1.0))
    print("max relative deviation embedding vs torch:", worst)
    assert worst < 1e-6


if __name__ == "__main__":
    main()
