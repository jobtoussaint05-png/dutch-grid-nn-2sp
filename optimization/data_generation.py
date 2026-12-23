"""
Training-data generation for the neural network.

1. Sample S first-stage plans x between a lower bound of 0 and the (deliberately unrealistically high) upper bounds.
2. For every plan x and every scenario w solve the second-stage problem  ->  Q(x, w).
3. Save x, Q and the scenarios, so later experiments can re-use / sub-sample the same data.
"""
from __future__ import annotations
import os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc

from config import DataGenConfig, ScenarioConfig, SolverConfig
from optimization.model_data import GridParams, ScenarioInputs, R, I, grid_fingerprint
from optimization.second_stage import SecondStageSolver
from utils import config_hash, ensure_dir


def sample_plans(grid: GridParams, n_samples: int, method: str, seed: int, power: float = 1.0, scale_min: float = 0.0) -> np.ndarray:
    """Returns [n_samples, n_x]: integer generator counts (first R*I) and continuous storage MWh (last R)."""
    ub = grid.x_upper()
    d = len(ub)
    if method == "lhs":
        u = qmc.LatinHypercube(d=d, seed=seed).random(n_samples)
    elif method == "uniform":
        u = np.random.default_rng(seed).random((n_samples, d))
    else:
        raise ValueError(f"unknown sampling_method '{method}'")
    x = ub[None, :] * u ** power
    if scale_min > 0:  # one log-uniform scale per plan -> plans that are small in ALL coordinates
        s = np.exp(np.random.default_rng(seed + 10_000).uniform(np.log(scale_min), 0.0, size=(n_samples, 1)))
        x = x * s
    x[:, : R * I] = np.rint(x[:, : R * I])
    return x


def _solve_scenario_column(args):
    """Worker: all plans for ONE scenario (model is built once, only the fixed capacities change)."""
    grid, sc_single, solver_cfg, X = args
    solver = SecondStageSolver(grid, sc_single, 0, solver_cfg)
    q = np.array([solver.solve(x) for x in X])
    solver.m.dispose()
    return q


def solve_second_stage_table(grid: GridParams, sc: ScenarioInputs, X: np.ndarray, solver_cfg: SolverConfig) -> np.ndarray:
    """Q[s, n] for every plan s and scenario n."""
    jobs = [(grid, sc.subset([n]), solver_cfg, X) for n in range(sc.N)]
    if solver_cfg.n_workers > 1 and sc.N > 1:
        with ProcessPoolExecutor(max_workers=min(solver_cfg.n_workers, sc.N)) as ex:
            cols = list(ex.map(_solve_scenario_column, jobs))
    else:
        cols = [_solve_scenario_column(j) for j in jobs]
    return np.stack(cols, axis=1)


def get_dataset(grid: GridParams, sc: ScenarioInputs, scen_cfg: ScenarioConfig, dg: DataGenConfig,
                solver_cfg: SolverConfig, n_samples: int, seed: int, cache_dir: str, label: str = "train") -> dict:
    """Generates (or loads from cache) a dataset {X [S,n_x], Q [S,N]}. The cache key contains the scenario config,
    sampling settings, grid parameters and stage-2 solver tolerances, so changing only the NN re-uses the data."""
    key = config_hash(scen_cfg, {"n": n_samples, "seed": seed, "m": dg.sampling_method, "p": dg.sampling_power, "smin": dg.sampling_scale_min,
                                 "grid": grid_fingerprint(grid), "gap": solver_cfg.stage2_mip_gap,
                                 "tl": solver_cfg.stage2_time_limit, "label": label})
    path = os.path.join(ensure_dir(cache_dir), f"data_{label}_{key}.npz")
    if dg.use_cache and os.path.exists(path):
        z = np.load(path)
        print(f"[data] loaded cached {label} dataset ({z['X'].shape[0]} plans x {z['Q'].shape[1]} scenarios)")
        return {"X": z["X"], "Q": z["Q"], "solve_time": float(z["solve_time"])}
    X = sample_plans(grid, n_samples, dg.sampling_method, seed, dg.sampling_power, dg.sampling_scale_min)
    t0 = time.perf_counter()
    Q = solve_second_stage_table(grid, sc, X, solver_cfg)
    dt = time.perf_counter() - t0
    nan = int(np.isnan(Q).sum())
    if nan:
        print(f"[data] WARNING: {nan} second-stage solves returned no solution (NaN); those rows are dropped")
    print(f"[data] {label}: solved {Q.size} second-stage problems in {dt:.1f}s")
    np.savez_compressed(path, X=X, Q=Q, raw=sc.raw, solve_time=dt)
    return {"X": X, "Q": Q, "solve_time": dt}
