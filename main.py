"""
Runs the complete pipeline for ONE ExperimentConfig:
  scenarios -> data generation (stage 2 solves) -> NN training/testing -> robustness tests
  -> full extensive-form model vs. NN-embedded model (objective + computation time)

Run:  python main.py            (uses the defaults in config.py - edit them there or build your own config)
"""
from __future__ import annotations
import json, os, time
from copy import deepcopy
import numpy as np
import pandas as pd

from config import ExperimentConfig
from utils import ensure_dir
from scenarios.generator import ScenarioGenerator
from optimization.model_data import build_grid_params, ScenarioInputs
from optimization.data_generation import get_dataset
from optimization.full_model import solve_full_model
from optimization.embedded_model import solve_embedded_model
from optimization.second_stage import evaluate_true_cost
from ml.dataset import make_split
from ml.train import train_network, predict_table
from analysis.metrics import evaluate_tables
from analysis import plots


def run_pipeline(cfg: ExperimentConfig, verbose: bool = True) -> dict:
    out_dir = ensure_dir(os.path.join(cfg.results_dir, cfg.name))
    cache_dir = ensure_dir(os.path.join(cfg.results_dir, "cache"))
    sc_cfg = cfg.scenario
    res: dict = {"name": cfg.name, "n_days": sc_cfg.n_days, "n_scenarios": sc_cfg.n_scenarios,
                 "extremity": sc_cfg.extremity, "n_samples": cfg.datagen.n_samples,
                 "hidden_layers": cfg.nn.hidden_layers, "nodes_per_layer": cfg.nn.nodes_per_layer,
                 "optimizer": cfg.nn.optimizer, "lr": cfg.nn.lr, "loss": cfg.nn.loss, "activation": cfg.nn.activation}

    # ------------------------------------------------------------------ 1. scenarios + grid
    gen = ScenarioGenerator(sc_cfg, cache_dir)
    train_set = gen.generate()
    grid = build_grid_params(cfg.grid, sc_cfg.n_days, sc_cfg.horizon)
    sc = ScenarioInputs(train_set.raw, grid, sc_cfg.variables)
    plots.scenario_plot(train_set.raw, sc_cfg.variables, os.path.join(out_dir, "scenarios.png"))

    # ------------------------------------------------------------------ 2. data generation (second-stage solves)
    data = get_dataset(grid, sc, sc_cfg, cfg.datagen, cfg.solver, cfg.datagen.n_samples, cfg.datagen.seed, cache_dir, "train")
    res["datagen_time_s"] = data["solve_time"]

    # ------------------------------------------------------------------ 3. neural network
    XI = sc.features(cfg.nn.scenario_features)
    split = make_split(data["X"], data["Q"], XI, grid.x_upper(), cfg.nn)
    model, hist = train_network(split, cfg.nn, verbose)
    res["nn_train_time_s"] = hist["train_time"]
    res["epochs_run"] = len(hist["train"])
    Qhat = predict_table(model, split.scalers, data["X"], XI)
    for part in ("train", "test"):
        plans = split.plans[part]
        if plans is None:                                    # split_by == "row": evaluate on the row indices
            s, n = split.idx[part]
            from analysis.metrics import regression_metrics
            res.update(regression_metrics(data["Q"][s, n], Qhat[s, n], f"{part}_scen_"))
        else:
            res.update(evaluate_tables(data["Q"], Qhat, plans, prefix=f"{part}_"))
    # plots on the test part
    s_te, n_te = split.idx["test"]
    plots.training_curve(hist, os.path.join(out_dir, "training_curve.png"))
    plots.parity_plot(data["Q"][s_te, n_te], Qhat[s_te, n_te], os.path.join(out_dir, "parity_test.png"))
    plots.residual_hist(data["Q"][s_te, n_te], Qhat[s_te, n_te], os.path.join(out_dir, "residuals_test.png"))

    # ------------------------------------------------------------------ 4. robustness: new scenarios with other extremities
    ev = cfg.evalcfg
    rows = []
    for e in sorted(set(ev.extremities) | {sc_cfg.extremity}):
        es = gen.generate(n_scenarios=ev.n_scenarios, extremity=e, seed=ev.seed)
        esc = ScenarioInputs(es.raw, grid, sc_cfg.variables)
        ecfg_s = deepcopy(sc_cfg); ecfg_s.extremity = e; ecfg_s.n_scenarios = ev.n_scenarios; ecfg_s.seed = ev.seed
        ed = get_dataset(grid, esc, ecfg_s, cfg.datagen, cfg.solver, ev.n_samples, ev.seed, cache_dir, f"eval")
        eq = predict_table(model, split.scalers, ed["X"], esc.features(cfg.nn.scenario_features))
        m = evaluate_tables(ed["Q"], eq, prefix="")
        m["extremity"] = e
        rows.append(m)
        for k, v in m.items():
            if k != "extremity":
                res[f"eval_e{e}_{k}"] = v
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "extremity_eval.csv"), index=False)
    plots.error_vs_extremity(pd.DataFrame(rows), os.path.join(out_dir, "error_vs_extremity.png"), "rel_mae_pct")

    # ------------------------------------------------------------------ 5. full model vs embedded model
    full = emb = None
    if cfg.embed.run_full_model:
        full = solve_full_model(grid, sc, cfg.solver)
        res.update({"full_" + k: v for k, v in full.items() if k != "x"})
    if cfg.embed.run_embedded_model:
        emb = solve_embedded_model(grid, sc, model, split.scalers, cfg.nn.scenario_features, cfg.solver, cfg.embed)
        res.update({"emb_" + k: v for k, v in emb.items() if k != "x"})
        if cfg.embed.evaluate_true_cost and emb["x"] is not None:
            true_op = evaluate_true_cost(grid, sc, emb["x"], cfg.solver)
            res["emb_true_objective"] = emb["investment_cost"] + true_op
            if full is not None and full.get("x") is not None:
                res["emb_regret_pct"] = 100 * (res["emb_true_objective"] - full["objective"]) / full["objective"]
                res["speedup_solve"] = full["solve_time"] / max(emb["solve_time"], 1e-9)
    if full is not None and emb is not None:
        plots.timing_bar({"full model": full["solve_time"], "NN embedded": emb["solve_time"]},
                         os.path.join(out_dir, "timing.png"))
        if full.get("x") is not None and emb.get("x") is not None:
            names = grid.x_names()
            pd.DataFrame({"var": names, "full": full["x"], "embedded": emb["x"]}).to_csv(
                os.path.join(out_dir, "investment_plans.csv"), index=False)

    # ------------------------------------------------------------------ 6. save
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump({"result": res, "config": cfg.to_dict()}, f, indent=2, default=str)
    if verbose:
        print("\n=== RESULT ===")
        for k, v in res.items():
            print(f"{k:32s} {v}")
    return res


if __name__ == "__main__":          # guard is REQUIRED on Windows (multiprocessing uses 'spawn')
    run_pipeline(ExperimentConfig())
