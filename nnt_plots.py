"""
Figures for nnt_experiments.py.   Usage:  python nnt_plots.py results_nnt
Every figure is made from the CSV tables in the results folder; a missing table only skips its figures.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

METHODS = ["uniform", "margin_lp", "margin_full"]
COLORS = {"uniform": "#257de0", "margin_lp": "#f47230", "margin_full": "#00b894"}      # fixed order, validated
MARKERS = {"uniform": "o", "margin_lp": "s", "margin_full": "^"}                        # identity never colour-only
SEQ = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]                                      # one hue, light -> dark
TEXT, GRID = "#333333", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 200})


def _read(rd, name):
    p = os.path.join(rd, f"{name}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _save(fig, rd, name):
    d = os.path.join(rd, "plots"); os.makedirs(d, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(d, f"{name}.png")); plt.close(fig)


def _by_method(ax, df, x, y, style="-", label_suffix="", logx=False):
    for m in METHODS:
        s = df[df.sampling == m].sort_values(x)
        if len(s) and y in s and s[y].notna().any():
            ax.plot(s[x], s[y], style, color=COLORS[m], marker=MARKERS[m], label=m + label_suffix)
    if logx:
        ax.set_xscale("log")
        vals = sorted(df[x].dropna().unique())
        ax.set_xticks(vals, [f"{v:g}" for v in vals])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def plot_window_validation(rd):
    df = _read(rd, "window_validation")
    if df is None or "window_hours" not in df:
        return
    g = df.groupby("window_hours").rel_diff_pct
    fig, ax = plt.subplots(figsize=(4.5, 3))
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, g.mean().values, 0.38, color=SEQ[1], label="mean deviation")
    ax.bar(xs + 0.2, g.apply(lambda v: v.abs().mean()).values, 0.38, color=SEQ[3], label="mean |deviation|")
    ax.set_xticks(xs, [f"{int(w)} h" for w in g.mean().index])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("window length"); ax.set_ylabel("sum of windows vs exact (%)")
    ax.set_title("V: cost of the long horizon approximated by windows", fontsize=9)
    ax.legend(); _save(fig, rd, "V_window_validation")


def plot_features(rd):
    df = _read(rd, "accuracy")
    if df is None or "groups" not in df:
        return
    n = df.n_samples.max()
    w = df[(df.n_samples == n)].copy()
    w = w[w.width == w.width.mode().iloc[0]]
    if w.groups.nunique() < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, col, ttl in [(axes[0], "test_rel_mae_pct", "own test plans"), (axes[1], "err_at_xstar_pct", "error at x*")]:
        _by_method(ax, w, "groups", col)
        ax.set_xticks(range(1, 6), ["mean", "+std", "+tails", "+persist.", "+joint"])
        ax.set_ylabel(col.replace("_", " ")); ax.set_title(f"F: {ttl}", fontsize=9)
        if col == "err_at_xstar_pct":
            ax.axhline(0, color="#999999", lw=0.8)
    axes[0].legend(); _save(fig, rd, "F_feature_groups")


def plot_data_size(rd):
    acc, dec = _read(rd, "accuracy"), _read(rd, "decisions")
    if acc is None:
        return
    a = acc[(acc.groups == acc.groups.max())]
    a = a[a.width == a.width.mode().iloc[0]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    _by_method(axes[0], a, "n_samples", "test_rel_mae_pct", logx=True)
    axes[0].set_ylabel("rel. MAE own test (%)")
    _by_method(axes[1], a, "n_samples", "testU_rel_mae_pct", logx=True)
    axes[1].set_ylabel("rel. MAE uniform test (%)"); axes[1].set_yscale("log")
    _by_method(axes[2], a, "n_samples", "err_at_xstar_pct", logx=True)
    axes[2].axhline(0, color="#999999", lw=0.8); axes[2].set_ylabel("error at x* (%)")
    for ax in axes:
        ax.set_xlabel("training plans")
    axes[0].legend(); fig.suptitle("D: accuracy vs number of training plans", fontsize=9)
    _save(fig, rd, "D_accuracy")
    if dec is None or "regret_pct" not in dec:
        return
    d = dec[(dec.groups == dec.groups.max())]
    d = d[d.width == d.width.mode().iloc[0]]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    _by_method(ax, d[d.box == "full"], "n_samples", "regret_pct", "-", " (full box)", logx=True)
    _by_method(ax, d[d.box == "sampling"], "n_samples", "regret_pct", "--", " (sampling box)", logx=True)
    ax.set_yscale("symlog", linthresh=1); ax.set_xlabel("training plans"); ax.set_ylabel("regret (%)")
    ax.set_title("D: regret of the surrogate plan", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, rd, "D_regret")


def plot_width(rd):
    dec = _read(rd, "decisions")
    if dec is None or "width" not in dec or dec.width.nunique() < 2:
        return
    d = dec[(dec.n_samples == dec.n_samples.max()) & (dec.groups == dec.groups.max()) & (dec.box == "full")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, col in zip(axes, ["regret_pct", "solve_time", "n_binaries"]):
        _by_method(ax, d, "width", col)
        ax.set_xscale("log", base=2); ax.set_xticks(sorted(d.width.unique()), sorted(d.width.unique()))
        ax.set_xlabel("neurons per hidden layer"); ax.set_ylabel(col.replace("_", " "))
    axes[0].legend(); fig.suptitle("N: size of Phi_E", fontsize=9)
    _save(fig, rd, "N_width")


def plot_generalisation(rd):
    df = _read(rd, "generalisation_acc")
    if df is None:
        return
    exts = sorted(df.extremity.unique())
    Nmax = df.N.max()
    fig, axes = plt.subplots(1, len(exts), figsize=(3.2 * len(exts), 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, exts):
        s = df[(df.extremity == e) & (df.N == Nmax)]
        _by_method(ax, s, "hours", "rel_mae_pct")
        ax.set_xscale("log"); ax.set_xticks(sorted(s.hours.unique()), [str(int(h)) for h in sorted(s.hours.unique())])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"extremity {e}", fontsize=9); ax.set_xlabel("horizon T (h)")
    axes[0].set_ylabel(f"rel. MAE, N = {Nmax} (%)"); axes[0].set_yscale("log"); axes[0].legend(fontsize=7)
    fig.suptitle("G: accuracy on unseen scenario sets (uniform test plans)", fontsize=9)
    _save(fig, rd, "G_accuracy")
    dec = _read(rd, "generalisation_dec")
    if dec is None or "rel_cost_xemb_pct" not in dec:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    _by_method(ax, dec, "extremity", "rel_cost_xemb_pct", "-", " x_emb")
    if "rel_cost_reopt_pct" in dec:
        _by_method(ax, dec, "extremity", "rel_cost_reopt_pct", "--", " re-optimised")
    if "rel_cost_xembbox_pct" in dec:
        _by_method(ax, dec, "extremity", "rel_cost_xembbox_pct", ":", " x_emb (sampling box)")
    if "rel_cost_reopt_box_pct" in dec:
        _by_method(ax, dec, "extremity", "rel_cost_reopt_box_pct", "-.", " re-opt. (sampling box)")
    ax.set_yscale("symlog", linthresh=10)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("extremity"); ax.set_ylabel("true cost vs x* (%)")
    ax.set_title(f"G: decisions on {int(dec.N.max())} x {int(dec.hours.max())} h", fontsize=9)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, rd, "G_decisions")


def plot_timing(rd):
    full, emb = _read(rd, "timing_full"), _read(rd, "timing_emb")
    if full is None or "solve_time" not in full:
        return
    f = full[full.status == 2]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for k, h in enumerate(sorted(f.hours.unique())):
        s = f[f.hours == h].sort_values("N")
        ax.plot(s.N, s.solve_time, "-", marker="o", color=SEQ[min(k, len(SEQ) - 1)], label=f"full, {int(h)} h")
    if emb is not None and "solve_time" in emb:
        e = emb.sort_values("scenario_hours")
        ax.scatter(e.N, e.solve_time, marker="x", color=COLORS["margin_lp"], label="embedded (all sizes)", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of scenarios N"); ax.set_ylabel("solve time (s)")
    ax.set_title("T: computation time", fontsize=9); ax.legend(fontsize=7)
    _save(fig, rd, "T_timing")


def make_all(rd):
    for fn in (plot_window_validation, plot_features, plot_data_size, plot_width, plot_generalisation, plot_timing):
        try:
            fn(rd)
        except Exception as e:                       # one broken figure never stops the others
            print(f"[plots] {fn.__name__} failed: {e}")


if __name__ == "__main__":
    make_all(sys.argv[1] if len(sys.argv) > 1 else "results_nnt")
