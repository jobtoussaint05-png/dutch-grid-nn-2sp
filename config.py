"""
Central configuration. EVERYTHING you want to vary in the thesis experiments lives here.
Every other module reads its settings from these dataclasses and derives all sizes
(horizon, number of inputs, number of variables, ...) from them - nothing is hard-coded.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Optional


# --------------------------------------------------------------------------- scenarios
@dataclass
class ScenarioConfig:
    data_path: str = "data/dutch_electricity_data_2024_2025.csv"
    use_synthetic_if_missing: bool = False      # generates a stand-in CSV if the real one is absent (TESTING ONLY)
    variables: List[str] = field(default_factory=lambda: [
        "electricity_demand_mwh", "price_norway_eur_mwh_2025",
        "price_germany_eur_mwh_2025", "wind_speed_ms", "solar_radiation_j_cm2"])
    n_scenarios: int = 12                      # months are spread evenly over the scenarios
    n_days: int = 2                            # days per scenario (horizon T = 24 * n_days)
    extremity: float = 1.0                     # 1 = baseline, >1 more extreme, <1 calmer (scales the VAR shocks)
    lags: int = 48                             # VAR memory in hours
    burn_in_hours: int = 24 * 14
    ridge: float = 10.0
    reference_year: int = 2025                 # year used for the start timestamps (only month/hour matter)
    seed: int = 42
    debug_horizon_hours: Optional[int] = None  # ONLY for smoke tests / restricted Gurobi licence: truncate horizon

    @property
    def horizon(self) -> int:
        full = 24 * self.n_days
        return full if self.debug_horizon_hours is None else min(full, self.debug_horizon_hours)


# --------------------------------------------------------------------------- grid / optimisation model
@dataclass
class GridConfig:
    # --- economics
    interest_rate: float = 0.05                # discount/"depreciation" rate used for annualisation
    load_shedding_cost: float = 5000.0         # EUR / MWh
    renewable_shortfall_cost: float = 150.0    # EUR / MWh below the renewable-share target (keeps stage 2 always feasible)
    min_renewable_share: float = 0.39          # rho (Dutch target, thesis Sec. 1.4)
    use_ramping: bool = False                  # optional constraint (8)
    integer_startups: bool = False             # SU/SD are integral automatically; continuous is much faster
    # --- upper bounds for sampling / embedding (deliberately unrealistically high)
    ub_multiplier: float = 2.0                 # each tech could alone cover ub_multiplier * peak regional demand
    ub_storage_hours: float = 12.0             # storage UB = hours * peak regional demand * ub_multiplier
    no_existing_capacity: bool = True          # True = start from an empty system (no existing generators or storage)
    max_new_nuclear: Optional[float] = 1  # cap on NEW nuclear units per region (None = no extra cap)
    max_new_storage_mwh: Optional[float] = 2000  # cap on NEW storage per region in MWh (None = no extra cap)

@dataclass
class SolverConfig:
    threads: int = 0                           # 0 = Gurobi default (full model / embedded model)
    mip_gap: float = 1e-3
    time_limit: float = 3600.0                 # full & embedded model
    stage2_mip_gap: float = 1e-3               # second stage solves for data generation
    stage2_time_limit: float = 10.0
    n_workers: int = 4                         # parallel processes for data generation
    output_flag: int = 0


# --------------------------------------------------------------------------- data generation
@dataclass
class DataGenConfig:
    n_samples: int = 2000                       # number of first-stage plans x (rows = n_samples * n_scenarios)
    sampling_method: str = "lhs"               # "lhs" (latin hypercube) | "uniform"
    seed: int = 1
    sampling_scale_min: float = 0.01           # >0: each plan is multiplied by s ~ logUniform(scale_min, 1)
    sampling_power: float = 1.5               # x = ub * u**p ; p>1 concentrates samples at smaller (more realistic) plans
    use_cache: bool = True


# --------------------------------------------------------------------------- neural network
@dataclass
class NNConfig:
    hidden_layers: int = 2
    nodes_per_layer: int = 32
    activation: str = "relu"                   # relu is required for the MILP embedding
    scenario_features: str = "raw"             # "raw" (5 variables/hour) | "processed" (demand/AF per region, prices)
    # --- learning method (all easily switchable) ---
    optimizer: str = "adam"                    # adam | adamw | sgd | rmsprop | lbfgs
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9                      # sgd / rmsprop
    scheduler: str = "plateau"                 # none | step | cosine | plateau
    loss: str = "mse"                          # mse | mae | huber
    epochs: int = 300
    batch_size: int = 128
    early_stopping_patience: int = 40          # 0 disables
    val_fraction: float = 0.1                  # taken from the TRAIN part, used for early stopping / scheduler
    test_fraction: float = 0.2                 # the 80/20 split
    split_by: str = "x"                        # "x": whole investment plans go to train OR test (no leakage) | "row"
    target_transform: str = "none"             # none | log1p
    seed: int = 0


# --------------------------------------------------------------------------- embedded model
@dataclass
class EmbedConfig:
    run_full_model: bool = True
    run_embedded_model: bool = True
    nonnegative_surrogate: bool = True         # force predicted Q >= 0 (true Q is always >= 0)
    evaluate_true_cost: bool = True            # re-solve stage 2 at the embedded solution to get its REAL cost


# --------------------------------------------------------------------------- robustness experiments
@dataclass
class EvalConfig:
    # extra test sets generated with different scenario extremity (NN keeps the training data it was given)
    extremities: List[float] = field(default_factory=lambda: [0.5, 1.5, 2.0])
    n_scenarios: int = 12
    n_samples: int = 50
    seed: int = 777


@dataclass
class ExperimentConfig:
    name: str = "base"
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    datagen: DataGenConfig = field(default_factory=DataGenConfig)
    nn: NNConfig = field(default_factory=NNConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    evalcfg: EvalConfig = field(default_factory=EvalConfig)
    results_dir: str = "results"

    def to_dict(self):
        return asdict(self)
