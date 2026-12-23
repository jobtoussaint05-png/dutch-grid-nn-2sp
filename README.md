# Investing in the Dutch electricity grid under uncertainty

Code for the bachelor thesis *Investing in the Dutch Electricity Grid under Uncertainty: A Neural-Network-Accelerated
Two-Stage Stochastic Program* (Job Toussaint, University of Groningen, 2026).

A two-stage stochastic investment model for a four-region Dutch power system is solved with a neural-network
surrogate (NN-E, after Neur2SP): the network predicts the expected second-stage cost of a scenario set and is
embedded in the investment problem as mixed-integer linear constraints.

## Requirements
- Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`)
- Gurobi with a valid licence. The restricted licence that comes with `pip install gurobipy` only suffices for the
  quick tests.

## Data
The scenario generator needs `data/dutch_electricity_data_2024_2025.csv` with hourly data for 2024–2025 (demand,
Norwegian and German day-ahead prices, wind speed and global radiation at De Bilt). Sources: NED (demand), Ember
(prices) and KNMI (weather); see the thesis, Section 4.1. The data file is not included in this repository.
If the file is missing, a synthetic stand-in is generated with a warning; it must not be used for results.

## Reproducing the thesis
```bash
python -m tests.test_smoke            # quick checks (6-hour horizon)
python -m tests.test_embedding
python nnt_experiments.py --quick     # short test run of all experiments (minutes)
python nnt_experiments.py             # all experiments of the thesis
```
Results are written as CSV tables and figures to the results folder (`plots/` for the figures); runs can be
resumed. `--only` runs a subset of the experiment blocks and `--force` recomputes cached results.
On Windows, keep the `if __name__ == "__main__":` guards, since data generation uses multiprocessing.

## Structure
| File | Content | Thesis |
|---|---|---|
| `config.py` | all settings: scenarios, data generation, network, evaluation, solver | Ch. 4–6, App. B |
| `scenarios/generator.py` | scenario generator: normal scores per month and hour, VAR(48), back-transform | Ch. 4 |
| `optimization/model_data.py` | all physical and economic parameters, conversion of weather to availability | Ch. 3, App. A |
| `optimization/data_generation.py` | sampling of plans and solving of the second-stage problems (cached on disk) | Sec. 5.1–5.2 |
| `ml/summary.py` | summarising function $s(\Xi)$: 25 statistics in 5 groups | Sec. 5.3 |
| `optimization/full_model.py` | extensive form of the two-stage problem | Ch. 3 |
| `optimization/embedded_model.py` | embedded model with big-M ReLU constraints | Sec. 5.4 |
| `nnt_experiments.py` | experiments 1–5 | Ch. 6 |
| `main.py` | per-scenario network (pilot study) | App. C |

All sizes (horizon $T$, network input size, number of variables) follow from `config.py`.

## Licence
MIT, see `LICENSE`.
