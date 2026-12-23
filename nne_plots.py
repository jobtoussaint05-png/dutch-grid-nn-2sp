"""
Figures for the NN-E experiments (reads only the CSV tables, can be re-run any time):
    python nne_plots.py results_nne

  plots/data_size/<metric>.png        metric vs number of training samples, one line per sampling method
  plots/neurons/<metric>.png          metric vs neurons per Phi_E layer (= MILP binaries), per sampling method
  plots/capacity.png                  installed capacity of the surrogate plans vs the full model
  plots/generalisation/<metric>.png   accuracy on UNSEEN windows vs set size K, one panel per method, line per extremity
  plots/generalisation/decisions.png  true cost of the plans on unseen sets relative to x*
  plots/window_validation.png         sum of 2-day windows vs exact long-horizon cost
  plots/timing.png                    full model vs embedded model solve time against problem size (+ extrapolation)
"""
from __future__ import annotations
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CAT = {"uniform": "#2a78d6", "margin_lp": "#eb6834", "margin_full": "#1baf7a"}
MARK = {"uniform": "o", "margin_lp": "s", "margin_full": "^"}
LS = {"uniform": "-", "margin_lp": "--", "margin_full": ":"}
SEQ = ["#9ec5f0", "#5a9fe3", "#2a78d6", "#14508f", "#0a2f57"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LABEL = {
    "test_rel_mae_pct": "rel. MAE on held-out plans [%]",
    "testU_rel_mae_pct": "rel. MAE on uniform held-out plans [%]",
    "test_r2": "R² on held-out plans", "testU_r2": "R² on uniform held-out plans",
    "err_at_xstar_pct": "NN error at the full-model optimum x* [%]",
    "regret_pct": "regret of the surrogate plan vs full model [%]",
    "x_dist_norm_l1": "mean |x_emb − x*| / ub", "n_vars_differ": "variables that differ from x* (of 24)",
    "nn_err_at_x_pct": "NN error at its own plan [%] (<0: underestimates)",
    "solve_time": "embedded solve time [s]", "mip_gap": "embedded MIP gap at termination",
    "n_binaries": "binaries in the embedded MILP", "train_time_s": "training time [s]",
    "rel_mae_pct": "rel. MAE of the predicted expected cost [%]", "r2": "R²",
    "err_at_x_star_pct": "NN error at x* on the unseen set [%]",
    "err_at_x_emb_pct": "NN error at its own plan on the unseen set [%]",
}


def style(ax, xl, yl, title=None):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel(xl, color=INK2, fontsize=9); ax.set_ylabel(yl, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def read(rd, name):
    p = os.path.join(rd, f"{name}.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def lines_by_method(df, x, metrics, out_dir, xlabel, logx=True):
    for col in [m for m in metrics if m in df and df[m].notna().any()]:
        fig, ax = plt.subplots(figsize=(6.2, 4.1))
        for m, sub in df.groupby("sampling"):
            s = sub.groupby(x)[col].mean().sort_index()
            ax.plot(s.index, s.values, marker=MARK.get(m, "o"), ls=LS.get(m, "-"), color=CAT.get(m, INK), lw=2, ms=7, label=m,
                    markeredgecolor="white", markeredgewidth=1.5)
        if logx:
            ax.set_xscale("log", base=2)
        xs = sorted(df[x].dropna().unique())
        ax.set_xticks(xs); ax.set_xticklabels([str(int(v)) for v in xs])
        if col in ("regret_pct", "err_at_xstar_pct", "nn_err_at_x_pct"):
            ax.axhline(0, color=INK2, lw=0.8)
        style(ax, xlabel, LABEL.get(col, col), col)
        ax.legend(frameon=False, fontsize=8)
        save(fig, os.path.join(out_dir, f"{col}.png"))


def capacity_plot(dec, rd):
    if dec.empty:
        return
    nmax = dec["n_samples"].max()
    sub = dec[(dec["n_samples"] == nmax) & (dec["block"] == "D")]
    if sub.empty or "emb_cap_wind_mw" not in sub:
        return
    techs = ["wind", "solar", "gas", "coal", "nuclear"]
    labels = ["full model"] + list(sub["sampling"])
    vals = [[sub.iloc[0][f"full_cap_{t}_mw"] / 1000 for t in techs]] + \
           [[r[f"emb_cap_{t}_mw"] / 1000 for t in techs] for _, r in sub.iterrows()]
    cols = [INK2] + [CAT.get(m, INK) for m in sub["sampling"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(vals)
    for k, (v, c, l) in enumerate(zip(vals, cols, labels)):
        ax.bar(np.arange(len(techs)) + (k - (len(vals) - 1) / 2) * w, v, w * 0.92, color=c, label=l)
    ax.set_xticks(range(len(techs))); ax.set_xticklabels(techs)
    style(ax, "", "installed new capacity [GW]", f"surrogate plans (n = {nmax}) vs full model")
    ax.legend(frameon=False, fontsize=8)
    save(fig, os.path.join(rd, "plots", "capacity.png"))


def generalisation_plots(ga, gd, rd):
    out = os.path.join(rd, "plots", "generalisation")
    if not ga.empty:
        methods = [m for m in CAT if m in set(ga["sampling"])]
        exts = sorted(ga["extremity"].unique())
        for col in [c for c in ("rel_mae_pct", "r2", "err_at_x_star_pct", "err_at_x_emb_pct") if c in ga]:
            fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 3.8), sharey=True, squeeze=False)
            for ax, m in zip(axes[0], methods):
                for k, e in enumerate(exts):
                    s = ga[(ga["sampling"] == m) & (ga["extremity"] == e)].sort_values("K")
                    ax.plot(s["K"], s[col], "-o", color=SEQ[min(k + 1, len(SEQ) - 1)], lw=2, ms=6,
                            label=f"extremity {e}", markeredgecolor="white", markeredgewidth=1.5)
                ax.set_xscale("log", base=2)
                ks = sorted(ga["K"].unique()); ax.set_xticks(ks); ax.set_xticklabels([str(int(v)) for v in ks])
                style(ax, "number of unseen windows in the set (K)", LABEL.get(col, col) if ax is axes[0][0] else "", m)
            axes[0][-1].legend(frameon=False, fontsize=8)
            save(fig, os.path.join(out, f"{col}.png"))
    if not gd.empty:
        cols = [c for c in ("rel_cost_xemb_pct", "rel_cost_reopt_pct", "rel_cost_xlp_pct") if c in gd]
        names = {"rel_cost_xemb_pct": "surrogate plan (decision problem)",
                 "rel_cost_reopt_pct": "surrogate re-optimised on the unseen set", "rel_cost_xlp_pct": "LP centre"}
        methods = [m for m in CAT if m in set(gd["sampling"])]
        fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 3.8), sharey=True, squeeze=False)
        for ax, m in zip(axes[0], methods):
            s = gd[gd["sampling"] == m].sort_values("extremity")
            for k, c in enumerate(cols):
                ax.plot(s["extremity"], s[c], marker="os^"[k], ls=["-", "--", ":"][k], color=[CAT[m], INK, INK2][k],
                        lw=2, ms=6, label=names[c], markeredgecolor="white", markeredgewidth=1.5)
            ax.axhline(0, color=INK2, lw=0.8)
            style(ax, "extremity of the unseen scenarios", "true cost vs x* on the same set [%]" if ax is axes[0][0] else "", m)
        axes[0][-1].legend(frameon=False, fontsize=7)
        save(fig, os.path.join(out, "decisions.png"))


def window_plot(wv, rd):
    if wv.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(wv["rel_diff_pct"], bins=20, color=CAT["uniform"], edgecolor="white")
    axes[0].axvline(0, color=INK2, lw=0.8)
    style(axes[0], "sum of windows − exact [% of exact]", "pairs (plan, scenario)", "2-day windows vs exact horizon")
    lim = [min(wv["exact"].min(), wv["windows_sum"].min()), max(wv["exact"].max(), wv["windows_sum"].max())]
    axes[1].plot(lim, lim, color=INK2, lw=0.8)
    axes[1].scatter(wv["exact"], wv["windows_sum"], s=18, color=CAT["uniform"], edgecolor="white", linewidth=0.8)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    style(axes[1], "exact operating cost [EUR]", "sum of window costs [EUR]")
    save(fig, os.path.join(rd, "plots", "window_validation.png"))


def timing_plot(tf, te, fit, rd):
    if tf.empty and te.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.6))
    if not tf.empty and "solve_time" in tf:
        ok = tf[tf["solve_time"].notna()]
        for k, (h, s) in enumerate(ok.groupby("hours")):
            s = s.sort_values("scenario_hours")
            ax.plot(s["scenario_hours"], s["solve_time"], "-o", color=SEQ[min(k + 1, len(SEQ) - 1)], lw=2, ms=6,
                    label=f"full model, {h / 24:.3g} days", markeredgecolor="white", markeredgewidth=1.5)
    if not te.empty and "solve_time" in te:
        s = te.sort_values("scenario_hours")
        ax.plot(s["scenario_hours"], s["solve_time"] + s["fingerprint_time"], "-^", color=CAT["margin_full"], lw=2,
                ms=7, label="embedded NN-E (fingerprint + solve)", markeredgecolor="white", markeredgewidth=1.5)
        big = s[s["scenario_hours"] == s["scenario_hours"].max()]
        if "full_predicted_time" in big and big["full_predicted_time"].notna().any():
            ax.scatter(big["scenario_hours"], big["full_predicted_time"], marker="*", s=180, color="#e34948",
                       zorder=5, label="full model, extrapolated")
    ax.set_xscale("log"); ax.set_yscale("log")
    style(ax, "problem size = scenarios × hours", "time [s]", "solve time vs problem size")
    ax.legend(frameon=False, fontsize=8)
    save(fig, os.path.join(rd, "plots", "timing.png"))


def make_all(rd: str):
    try:
        with open(os.path.join(rd, "settings.json")) as f:
            base_w = json.load(f)["nne"]["arch"]["phi_hidden"][0]
    except Exception:
        base_w = 32
    acc, dec = read(rd, "accuracy"), read(rd, "decisions")
    plots = os.path.join(rd, "plots")
    if not acc.empty:
        m = acc.merge(dec, on=["run", "sampling", "n_samples", "width", "block"], how="left", suffixes=("", "_dec"))
        lines_by_method(m[m["width"] == base_w], "n_samples",
                        ["test_rel_mae_pct", "testU_rel_mae_pct", "test_r2", "err_at_xstar_pct", "regret_pct",
                         "x_dist_norm_l1", "n_vars_differ", "nn_err_at_x_pct", "solve_time", "mip_gap", "train_time_s"],
                        os.path.join(plots, "data_size"), "number of training samples")
        nmax = m["n_samples"].max()
        lines_by_method(m[m["n_samples"] == nmax], "width",
                        ["test_rel_mae_pct", "testU_rel_mae_pct", "err_at_xstar_pct", "regret_pct", "x_dist_norm_l1",
                         "n_binaries", "solve_time", "mip_gap"], os.path.join(plots, "neurons"),
                        "neurons per layer of Φ_E")
    capacity_plot(dec, rd)
    generalisation_plots(read(rd, "generalisation_acc"), read(rd, "generalisation_dec"), rd)
    window_plot(read(rd, "window_validation"), rd)
    timing_plot(read(rd, "timing_full"), read(rd, "timing_emb"), read(rd, "timing_fit"), rd)


if __name__ == "__main__":
    make_all(sys.argv[1] if len(sys.argv) > 1 else "results_nne")
    print("plots written")
