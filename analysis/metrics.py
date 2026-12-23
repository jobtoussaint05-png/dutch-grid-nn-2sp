"""Standard regression metrics (per-scenario Q and plan-level expected Q)."""
import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> dict:
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[ok], y_pred[ok]
    err = y_pred - y_true
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y_true - y_true.mean()) ** 2)
    return {
        f"{prefix}mae": float(np.mean(np.abs(err))),
        f"{prefix}rmse": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}mape_pct": float(100 * np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-9))),
        f"{prefix}rel_mae_pct": float(100 * np.mean(np.abs(err)) / max(np.mean(np.abs(y_true)), 1e-9)),  # MAE / mean|Q|
        f"{prefix}max_abs_err": float(np.max(np.abs(err))),
        f"{prefix}r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        f"{prefix}n": int(len(y_true)),
    }


def evaluate_tables(Q_true: np.ndarray, Q_pred: np.ndarray, plans=None, scen_idx=None, prefix: str = "") -> dict:
    """Metrics on the per-scenario values and on the plan-level expected cost E_w[Q] (what the MILP actually uses)."""
    if plans is not None:
        Q_true, Q_pred = Q_true[plans], Q_pred[plans]
    m = regression_metrics(Q_true, Q_pred, prefix + "scen_")
    m.update(regression_metrics(np.nanmean(Q_true, axis=1), np.nanmean(Q_pred, axis=1), prefix + "exp_"))
    return m
