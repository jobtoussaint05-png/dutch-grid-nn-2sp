"""Tiny end-to-end run (6-hour horizon, 3 scenarios) - fits in Gurobi's restricted/size-limited licence.
Run:  python -m tests.test_smoke   (from the project root)"""
from config import ExperimentConfig
from main import run_pipeline


def tiny_config(name="smoke") -> ExperimentConfig:
    c = ExperimentConfig(name=name, results_dir="results_smoke")
    c.scenario.n_scenarios, c.scenario.n_days, c.scenario.debug_horizon_hours = 3, 1, 6
    c.datagen.n_samples = 40
    c.solver.n_workers = 1
    c.nn.hidden_layers, c.nn.nodes_per_layer, c.nn.epochs = 2, 8, 80
    c.evalcfg.extremities, c.evalcfg.n_scenarios, c.evalcfg.n_samples = [2.0], 3, 10
    return c


if __name__ == "__main__":
    run_pipeline(tiny_config())
