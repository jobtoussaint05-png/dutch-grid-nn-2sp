"""
Graphs for the night experiments: ONE graph per measurement, comparing all experiments.
Reads only the aggregated CSVs, so it can be re-run any time:   python night_plots.py results_night

  plots/nn/<metric>.png            NN / data measurements vs #plans, one line per sampling method
  plots/decisions/<metric>.png     embedded-model measurements vs #plans, one line per sampling x embedding box
  plots/extremity/<metric>.png     NN accuracy vs scenario extremity, one line per #plans, one panel per sampling
  plots/oos/<metric>.png           true cost / regret of the decisions on the extremity scenario sets
  plots/plans/<variant>.png        heat map of the chosen investment plans (x / ub) vs the full model
  plots/refinement/<metric>.png    iterative refinement, metric vs round

  python night_plots.py --compare results_night results_night_scen120
      -> results_night_scen120/plots/compare_scenarios/<metric>.png : NN accuracy on the unseen extremity
         scenario sets, one line per number of TRAINING scenarios, one panel per sampling method
         (only #plans present in all folders are used) + compare_scenarios.csv
"""
from __future__ import annotations
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#008300", "#eda100", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ID_COLS = {"run", "sampling", "n_samples", "nn_seed", "train_extremity", "n_scenarios", "n_days", "variant",
           "extremity", "round", "status", "error"}
PRETTY = {
    "regret_pct": "regret of the embedded solution vs full model [%]",
    "true_objective": "true objective of the embedded solution [EUR]",
    "nn_err_at_x_pct": "NN error at the embedded solution [%] (<0: NN underestimates)",
    "nn_err_at_xfull_pct": "NN error at the full-model optimum x* [%]",
    "test_exp_rel_mae_pct": "test rel. MAE, expected Q [%]",
    "test_scen_rel_mae_pct": "test rel. MAE, per scenario Q [%]",
    "solve_time": "embedded solve time [s]",
    "mip_gap": "embedded MIP gap at termination",
    "x_dist_norm_l1": "mean |x_emb - x*| / ub",
    "best_sampled_plan_regret_pct": "best plan in the training data vs full model [%]",
    "dist_xfull_to_nearest_plan": "distance x* to nearest training plan (mean |dx|/ub)",
    "surrogate_prefers_emb": "surrogate prefers x_emb over x* (1 = yes: model error, 0 = solver error)",
    "regret_vs_full_pct": "true cost vs full model on the same scenario set [%]",
    "nn_err_at_xstar_pct": "NN error in expected Q at x* on unseen scenarios [%]",
    "nn_scen_rel_mae_at_xstar_pct": "NN rel. MAE per scenario at x* on unseen scenarios [%]",
    "exp_rel_mae_pct": "rel. MAE, expected Q [%]",
    "scen_rel_mae_pct": "rel. MAE, per scenario Q [%]",
}
REF_LINES = {"true_objective": "full_objective", "solve_time": "full_solve_time", "true_op_cost": "true_op_at_xfull"}


def _style(ax, xlabel, ylabel, title=None):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9); ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _numeric_cols(df):
    return [c for c in df.columns if c not in ID_COLS and pd.api.types.is_numeric_dtype(df[c])
            and df[c].notna().any() and df[c].nunique(dropna=True) > 0]


def _lines(ax, df, group_cols, x, y):
    """One line per group; mean over seeds with a min/max band when there are several."""
    groups = list(df.groupby(group_cols, dropna=False))
    for k, (key, sub) in enumerate(groups):
        agg = sub.groupby(x)[y].agg(["mean", "min", "max"]).sort_index()
        if agg["mean"].isna().all():
            continue
        lab = " · ".join(str(v) for v in (key if isinstance(key, tuple) else (key,)))
        col = CAT[k % len(CAT)]
        ax.plot(agg.index, agg["mean"], marker="os^D"[k % 4], ls=["-", "--", ":", "-."][k % 4], color=col, lw=2,
                ms=7 - k % 3, label=lab,
                markeredgecolor="white", markeredgewidth=1.5)
        if (agg["max"] > agg["min"]).any():
            ax.fill_between(agg.index, agg["min"], agg["max"], color=col, alpha=0.15, lw=0)
    return len(groups)


def metric_vs_n(df: pd.DataFrame, group_cols, out_dir: str):
    if df.empty:
        return
    df = df.copy()
    if df["train_extremity"].nunique() > 1 and "train_extremity" not in group_cols:
        group_cols = list(group_cols) + ["train_extremity"]
    for col in _numeric_cols(df):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ng = _lines(ax, df, group_cols, "n_samples", col)
        ref = REF_LINES.get(col)
        if ref in df and df[ref].notna().any():
            ax.axhline(df[ref].dropna().iloc[0], color=INK, ls="--", lw=1, label="full model")
        ax.set_xscale("log", base=2)
        ns = sorted(df["n_samples"].unique()); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
        _style(ax, "number of training plans", PRETTY.get(col, col), col)
        if ng > 1 or ref in df:
            ax.legend(frameon=False, fontsize=8)
        _save(fig, os.path.join(out_dir, f"{col}.png"))


def metric_vs_extremity(df: pd.DataFrame, panel_cols, out_dir: str):
    if df.empty:
        return
    panels = list(df.groupby(panel_cols, dropna=False))
    ns = sorted(df["n_samples"].unique())
    cmap = plt.get_cmap("Blues")
    colors = {n: cmap(0.35 + 0.6 * i / max(1, len(ns) - 1)) for i, n in enumerate(ns)}
    for col in _numeric_cols(df):
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.9), sharey=True, squeeze=False)
        for ax, (key, sub) in zip(axes[0], panels):
            for n in ns:
                s = sub[sub["n_samples"] == n].groupby("extremity")[col].mean().sort_index()
                if len(s):
                    ax.plot(s.index, s.values, "-o", color=colors[n], lw=2, ms=6, label=f"{n} plans",
                            markeredgecolor="white", markeredgewidth=1.5)
            lab = " · ".join(str(v) for v in (key if isinstance(key, tuple) else (key,)))
            _style(ax, "scenario extremity factor", PRETTY.get(col, col) if ax is axes[0][0] else "", lab)
        axes[0][-1].legend(frameon=False, fontsize=8)
        fig.suptitle(col, x=0.01, ha="left", fontsize=10, color=INK)
        _save(fig, os.path.join(out_dir, f"{col}.png"))


def plan_heatmaps(results_dir: str, out_dir: str):
    runs_dir = os.path.join(results_dir, "runs")
    by_variant = {}
    for name in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, name, "plans.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        samp, n = name.split("_")[0], int(name.split("_n")[-1].split("_")[0])
        for c in [c for c in d.columns if c.startswith("emb ")]:
            by_variant.setdefault(f"{samp} - {c[4:]}", {"vars": d["var"], "ub": d["ub"], "full": d["full"], "rows": {}})
            by_variant[f"{samp} - {c[4:]}"]["rows"][n] = d[c].values
    for v, info in by_variant.items():
        ns = sorted(info["rows"])
        labels = ["full model"] + [f"n={n}" for n in ns]
        M = np.vstack([info["full"].values] + [info["rows"][n] for n in ns]) + 0.0   # +0.0 removes "-0"
        rel = M / np.maximum(info["ub"].values[None, :], 1)
        fig, ax = plt.subplots(figsize=(14, 0.5 * len(labels) + 2.2))
        im = ax.imshow(rel, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isnan(M[i, j]):
                    continue
                txt = f"{abs(M[i, j]) if M[i, j] == 0 else M[i, j]:.3g}" if M[i, j] < 1e4 else f"{M[i, j]:.2e}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6, color="white" if rel[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(info["vars"]))); ax.set_xticklabels(info["vars"], rotation=70, fontsize=7)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(f"investment plans ({v}); colour = x / ub", loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.02)
        _save(fig, os.path.join(out_dir, f"{v.replace(' ', '_')}.png"))


def refinement_plots(df: pd.DataFrame, out_dir: str):
    for col in _numeric_cols(df):
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, (run, sub) in enumerate(df.groupby("run")):
            sub = sub.sort_values("round")
            ax.plot(sub["round"], sub[col], "-o", color=CAT[k % len(CAT)], lw=2, ms=6, label=run,
                    markeredgecolor="white", markeredgewidth=1.5)
        ref = REF_LINES.get(col)
        if ref in df and df[ref].notna().any():
            ax.axhline(df[ref].dropna().iloc[0], color=INK, ls="--", lw=1, label="full model")
        ax.set_xticks(sorted(df["round"].unique()))
        _style(ax, "refinement round", PRETTY.get(col, col), col)
        ax.legend(frameon=False, fontsize=8)
        _save(fig, os.path.join(out_dir, f"{col}.png"))


def make_all(results_dir: str):
    out = os.path.join(results_dir, "plots")
    rd = lambda f: pd.read_csv(os.path.join(results_dir, f)) if os.path.exists(os.path.join(results_dir, f)) else pd.DataFrame()
    nn, dec, ext, oos, ref = (rd(f) for f in ("nn_results.csv", "decision_results.csv", "nn_extremity.csv",
                                               "oos_extremity.csv", "refinement.csv"))
    if not nn.empty:
        metric_vs_n(nn, ["sampling"], os.path.join(out, "nn"))
    if not dec.empty:
        metric_vs_n(dec, ["sampling", "variant"], os.path.join(out, "decisions"))
    if not ext.empty:
        metric_vs_extremity(ext, ["sampling"], os.path.join(out, "extremity"))
    if not oos.empty:
        metric_vs_extremity(oos[oos["variant"] != "full model"], ["sampling", "variant"], os.path.join(out, "oos"))
    if os.path.isdir(os.path.join(results_dir, "runs")):
        plan_heatmaps(results_dir, os.path.join(out, "plans"))
    if not ref.empty:
        refinement_plots(ref, os.path.join(out, "refinement"))


COMPARE_METRICS = ["exp_rel_mae_pct", "scen_rel_mae_pct", "exp_r2", "scen_r2", "exp_mae", "scen_mae",
                   "nn_err_at_xstar_pct", "nn_scen_rel_mae_at_xstar_pct"]


def compare_scenarios(dirs):
    """NN accuracy on unseen extremity sets for different numbers of TRAINING scenarios (one folder each)."""
    frames = [pd.read_csv(os.path.join(d, "nn_extremity.csv")).assign(folder=d) for d in dirs
              if os.path.exists(os.path.join(d, "nn_extremity.csv"))]
    if len(frames) < 1:
        print("no nn_extremity.csv found"); return
    df = pd.concat(frames, ignore_index=True)
    common = set.intersection(*[set(f["n_samples"]) for f in frames])
    df = df[df["n_samples"].isin(common)]
    out = os.path.join(dirs[-1], "plots", "compare_scenarios")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(dirs[-1], "compare_scenarios.csv"), index=False)
    samplings = sorted(df["sampling"].unique())
    scen = sorted(df["n_scenarios"].unique())
    for col in [c for c in COMPARE_METRICS if c in df and df[c].notna().any()]:
        fig, axes = plt.subplots(1, len(samplings), figsize=(4.8 * len(samplings), 3.9), sharey=True, squeeze=False)
        for ax, smp in zip(axes[0], samplings):
            for k, N in enumerate(scen):
                for n in sorted(common):
                    sub = df[(df["sampling"] == smp) & (df["n_scenarios"] == N) & (df["n_samples"] == n)]
                    s_ = sub.groupby("extremity")[col].mean().sort_index()
                    if s_.notna().any():
                        lab = f"{N} train scenarios" + (f", {n} plans" if len(common) > 1 else "")
                        ax.plot(s_.index, s_.values, marker="os^D"[k % 4], ls=["-", "--", ":", "-."][k % 4],
                                color=CAT[k % len(CAT)], lw=2, ms=6, label=lab, markeredgecolor="white",
                                markeredgewidth=1.5)
            if col.endswith("_pct") and "err_at" in col:
                ax.axhline(0, color=INK2, lw=0.8)
            _style(ax, "extremity of the unseen scenarios", PRETTY.get(col, col) if ax is axes[0][0] else "", smp)
        axes[0][-1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{col}  (unseen scenarios)", x=0.01, ha="left", fontsize=10, color=INK)
        _save(fig, os.path.join(out, f"{col}.png"))
    print(f"comparison plots -> {out}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--compare":
        compare_scenarios(sys.argv[2:])
    else:
        make_all(sys.argv[1] if len(sys.argv) > 1 else "results_night")
        print("plots written")
