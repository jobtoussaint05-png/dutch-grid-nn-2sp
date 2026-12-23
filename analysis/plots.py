"""Plots for the thesis. All functions save a PNG and close the figure."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def training_curve(hist: dict, path: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(hist["train"], label="train"); ax.semilogy(hist["val"], label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss (scaled)"); ax.legend(); ax.grid(alpha=.3)
    _save(fig, path)


def parity_plot(y_true, y_pred, path: str, title: str = "Test set: predicted vs actual Q"):
    y_true, y_pred = np.ravel(y_true) / 1e6, np.ravel(y_pred) / 1e6
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=6, alpha=.4)
    lo, hi = np.nanmin([y_true, y_pred]), np.nanmax([y_true, y_pred])
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("actual Q [M EUR]"); ax.set_ylabel("predicted Q [M EUR]"); ax.set_title(title); ax.grid(alpha=.3)
    _save(fig, path)


def residual_hist(y_true, y_pred, path: str):
    r = (np.ravel(y_pred) - np.ravel(y_true)) / 1e6
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(r[~np.isnan(r)], bins=50); ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("prediction error [M EUR]"); ax.set_ylabel("count"); ax.grid(alpha=.3)
    _save(fig, path)


def error_vs_extremity(df, path: str, metric: str = "rel_mae_pct"):
    """df columns: extremity, scen_<metric>, exp_<metric>"""
    fig, ax = plt.subplots(figsize=(6, 4))
    for col in (f"scen_{metric}", f"exp_{metric}"):
        if col in df:
            ax.plot(df["extremity"], df[col], "o-", label=col)
    ax.set_xlabel("scenario extremity factor"); ax.set_ylabel(metric); ax.legend(); ax.grid(alpha=.3)
    _save(fig, path)


def timing_bar(times: dict, path: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(list(times), list(times.values()))
    ax.set_ylabel("solve time [s]"); ax.set_yscale("log")
    _save(fig, path)


def scenario_plot(raw, variables, path: str, start_label: str = ""):
    N, T, K = raw.shape
    fig, axes = plt.subplots(K, 1, figsize=(14, 2.4 * K), sharex=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        for s in range(N):
            ax.plot(raw[s, :, i], lw=1)
        for d in range(1, T // 24):
            ax.axvline(d * 24, color="grey", lw=.5, ls="--")
        ax.set_ylabel(variables[i], fontsize=7); ax.grid(alpha=.3)
    axes[-1].set_xlabel("hours since scenario start")
    _save(fig, path)
