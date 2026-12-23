"""
Thesis experiments: loop over the factors you want to test and collect ONE table (results/experiments.csv).
Generated stage-2 data is cached, so e.g. architecture sweeps do not re-solve any optimisation problem.
Run:  python run_experiments.py
"""
from copy import deepcopy
import os
import pandas as pd

from config import ExperimentConfig
from main import run_pipeline


def main():
    base = ExperimentConfig()
    experiments = []

    # --- (a) number of days in the scenarios
    for d in [1, 2, 3]:
        c = deepcopy(base); c.name = f"days{d}"; c.scenario.n_days = d
        experiments.append(c)

    # --- (b) scenario extremity (training-set extremity; evaluation on other extremities happens automatically)
    for e in [0.5, 1.0, 1.5, 2.0]:
        c = deepcopy(base); c.name = f"ext{e}"; c.scenario.extremity = e
        experiments.append(c)

    # --- (c) network architecture
    for layers in [1, 2, 3]:
        for nodes in [16, 32, 64]:
            c = deepcopy(base); c.name = f"arch_{layers}x{nodes}"
            c.nn.hidden_layers, c.nn.nodes_per_layer = layers, nodes
            c.embed.run_full_model = False; c.embed.run_embedded_model = False     # accuracy only, skip the MILPs
            experiments.append(c)

    # --- (d) learning method
    for opt, lr in [("adam", 1e-3), ("adamw", 1e-3), ("sgd", 1e-2), ("rmsprop", 1e-3), ("lbfgs", 1.0)]:
        c = deepcopy(base); c.name = f"opt_{opt}"; c.nn.optimizer, c.nn.lr = opt, lr
        c.embed.run_full_model = False; c.embed.run_embedded_model = False
        experiments.append(c)

    # --- (e) amount of training data
    for n in [50, 100, 200, 400]:
        c = deepcopy(base); c.name = f"samples{n}"; c.datagen.n_samples = n
        c.embed.run_full_model = False; c.embed.run_embedded_model = False
        experiments.append(c)

    rows = []
    for c in experiments:
        print(f"\n######## {c.name} ########")
        try:
            rows.append(run_pipeline(c, verbose=False))
        except Exception as ex:                 # keep going if one setting fails
            print(f"FAILED {c.name}: {ex}")
            rows.append({"name": c.name, "error": str(ex)})
        pd.DataFrame(rows).to_csv(os.path.join(base.results_dir, "experiments.csv"), index=False)


if __name__ == "__main__":          # guard required on Windows
    main()
