"""
Measures how long one second-stage solve takes for a given horizon, and extrapolates the data-generation time.
Run from the project root:   python time_datagen.py --days 30 --scenarios 240 --plans 1000 4000
(It solves only --test-plans x --test-scen problems, so it takes a few minutes, not days.)
"""
import argparse, time
from copy import deepcopy
import numpy as np

from config import ExperimentConfig
from scenarios.generator import ScenarioGenerator
from optimization.model_data import build_grid_params, ScenarioInputs
from optimization.data_generation import sample_plans
from optimization.second_stage import SecondStageSolver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--scenarios", type=int, default=240)
    ap.add_argument("--plans", type=int, nargs="+", default=[1000, 4000])
    ap.add_argument("--test-plans", type=int, default=20)
    ap.add_argument("--test-scen", type=int, default=3)
    a = ap.parse_args()

    cfg = ExperimentConfig()
    sc_cfg = deepcopy(cfg.scenario); sc_cfg.n_days = a.days; sc_cfg.n_scenarios = a.test_scen
    gen = ScenarioGenerator(sc_cfg, "results/cache")
    grid = build_grid_params(cfg.grid, a.days, sc_cfg.horizon)
    sc = ScenarioInputs(gen.generate().raw, grid, sc_cfg.variables)
    dg = cfg.datagen
    X = sample_plans(grid, a.test_plans, dg.sampling_method, 123, dg.sampling_power, dg.sampling_scale_min)

    build, solve, hit_limit = [], [], 0
    for n in range(sc.N):
        t0 = time.perf_counter()
        s = SecondStageSolver(grid, sc.subset([n]), 0, cfg.solver)
        build.append(time.perf_counter() - t0)
        for x in X:
            t0 = time.perf_counter(); s.solve(x); solve.append(time.perf_counter() - t0)
            hit_limit += s.m.Runtime >= cfg.solver.stage2_time_limit - 1e-3
        if n == 0:
            print(f"model per scenario: {s.m.NumVars:,} variables ({s.m.NumIntVars:,} integer), "
                  f"{s.m.NumConstrs:,} constraints")
        s.m.dispose()

    solve = np.array(solve)
    print(f"build per scenario: {np.mean(build):.1f} s")
    print(f"solve per (plan, scenario): mean {solve.mean():.2f} s, median {np.median(solve):.2f} s, "
          f"max {solve.max():.2f} s, hit the {cfg.solver.stage2_time_limit:.0f} s limit: {hit_limit}/{len(solve)}")
    w = cfg.solver.n_workers
    for S in a.plans:
        total = S * a.scenarios * solve.mean() / w + a.scenarios * np.mean(build) / w
        print(f"  {S:5d} plans x {a.scenarios} scenarios = {S * a.scenarios:,} solves  ->  "
              f"~{total / 3600:.1f} h with {w} workers")


if __name__ == "__main__":      # required on Windows
    main()
