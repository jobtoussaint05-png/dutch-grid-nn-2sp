# Investing in the Dutch electricity grid under uncertainty

Code for the bachelor thesis *Investing in the Dutch Electricity Grid under Uncertainty: A Neural-Network-Accelerated
Two-Stage Stochastic Program* (Job Toussaint, University of Groningen, 2026).

A two-stage stochastic investment model for a four-region Dutch power system is solved with a neural-network
surrogate (NN-E, after Neur2SP). The network predicts the expected second-stage cost per hour of a scenario set from

    [ plan x / x_ub | summary s(Xi) of all scenarios (25 statistics) | horizon T / 720 ]

and is embedded in the investment problem as mixed-integer linear (big-M ReLU) constraints.

## Requirements
- Python 3 with the packages in `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```
- **Gurobi with a full licence** (free for academic use). The size-limited licence that comes with
  `pip install gurobipy` is only enough for the quick run and the tests below.

## Data
The scenario generator reads `data/dutch_electricity_data_2024_2025.csv`: hourly data for 2024–2025 with the columns

| column | content | source |
|---|---|---|
| `datetime_utc` | timestamp (UTC) | – |
| `electricity_demand_mwh` | national electricity demand | NED (ned.nl) |
| `price_norway_eur_mwh_2025` | day-ahead price Norway, in 2025 euros | Ember |
| `price_germany_eur_mwh_2025` | day-ahead price Germany, in 2025 euros | Ember |
| `wind_speed_ms` | hourly mean wind speed at 10 m, De Bilt | KNMI |
| `solar_radiation_j_cm2` | global radiation per hour, De Bilt | KNMI |

The data file is not included in this repository; see Section 4.1 of the thesis for the sources.
**If the file is missing, a synthetic stand-in is generated and a warning is printed. Never use that for results.**

## Running the thesis experiments
Run all commands from the project root.

```bash
# 1. quick test of the whole pipeline (tiny sizes, about 10 minutes, fits the size-limited licence)
python nnt_experiments.py --quick                 # -> results_nnt_quick/

# 2. the experiments of the thesis (experiments 1-5)
python nnt_experiments.py --only F,D,N,G,T        # -> results_nnt_run2/

# 3. figures
python nnt_plots.py results_nnt_run2              # -> results_nnt_run2/plots/
```

The experiment blocks correspond to Chapter 6 of the thesis:

| block | experiment | content |
|---|---|---|
| `F` | 1 | groups of the summarising function added one by one |
| `D` | 2 | three sampling methods x number of training plans; accuracy and regret (full box and sampling box) |
| `N` | 3 | width of the network |
| `G` | 4 | unseen scenario sets, horizons and extremities |
| `T` | 5 | computation times of the full and the embedded model, and the problem of 240 scenarios x 720 h |
| `V` | – | horizon check (not reported in the thesis) |

Before the first block, the run generates the scenario pools, solves the decision problem (12 scenarios x 96 h)
with the full model and its LP relaxation, and generates the training data of the three sampling methods
(`uniform`, `margin_lp`, `margin_full`). This is by far the longest part: the full run takes many hours.

The run is resumable: finished parts are stored in the results folder and skipped when the command is run again.
`--force` recomputes everything. The tables are written as CSV files and a log to `log.txt`; the settings of the
run are saved in `settings.json`.

On Windows, keep the `if __name__ == "__main__":` guards: the data generation uses multiprocessing.

### Notes on the cache
- If the folder `results_nnt/cache` from an earlier run exists, cached training data are read from it (read-only);
  otherwise everything is computed from scratch. Results do not depend on this.
- The fitted scenario generator is cached in `results/cache`.

## Settings
| what | where |
|---|---|
| sizes, sampling boxes, network, solver limits of the experiments | `NNTExpConfig` at the top of `nnt_experiments.py` |
| scenario generator (VAR order, data path, variables) | `ScenarioConfig` in `config.py` |
| physical and economic parameters (costs, capacities, regions) | `optimization/model_data.py` (Appendix A) |

## Structure
| file | content | thesis |
|---|---|---|
| `nnt_experiments.py` | all experiments of the thesis | Ch. 6 |
| `nnt_plots.py` | figures from the CSV tables | Ch. 6 |
| `config.py` | general settings | – |
| `scenarios/generator.py` | scenario generator: normal scores per month and hour, VAR(48), back-transform | Ch. 4 |
| `scenarios/synthetic_data.py` | synthetic stand-in data, only for testing without the data file | – |
| `optimization/model_data.py` | parameters; conversion of weather to wind and solar availability | Ch. 3, App. A |
| `optimization/second_stage.py` | second-stage problem of one scenario | Sec. 3.4 |
| `optimization/full_model.py` | full model (extensive form) | Ch. 3 |
| `optimization/data_generation.py` | sampling of plans and solving of the second-stage problems | Sec. 5.1–5.2 |
| `optimization/nnt_core.py` | decision problem, sampling boxes, embedded model of NN-E | Ch. 5 |
| `optimization/embedded_model.py` | big-M ReLU embedding | Sec. 5.4 |
| `ml/summary.py` | summarising function s(Xi): 25 statistics in 5 groups | Sec. 5.3 |
| `ml/nnt.py`, `ml/network.py`, `ml/train.py`, `ml/dataset.py` | network, training and data handling | Sec. 5.3 |
| `analysis/` | metrics and plots | – |
| `tests/` | quick checks: `python -m tests.test_smoke`, `python -m tests.test_embedding` | – |
| `utils.py` | helpers (cache keys, timers, folders) | – |

### Earlier scripts
These belong to earlier versions of the method and are not used for the results in the thesis.

| file | content |
|---|---|
| `main.py`, `run_experiments.py` | per-scenario network (pilot study, Appendix C) |
| `nne_experiments.py`, `nne_plots.py`, `optimization/nne_core.py`, `ml/nne.py` | first version of NN-E, without mixed horizons |
| `night_experiments.py`, `night_plots.py` | earlier experiment runs |
| `time_datagen.py` | estimate of the data-generation time for a given horizon and number of plans |

## Licence
MIT, see `LICENSE`.
