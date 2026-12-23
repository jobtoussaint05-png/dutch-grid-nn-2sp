"""
Hand-made summarising function s(Xi) of a scenario set (thesis Sec. 3.3.3).

A scenario set Xi (any number of scenarios N, any length T) is mapped to a fixed vector of statistics that do not
depend on N, T or the order of the hours. All statistics are computed over ALL hours of ALL scenarios pooled, with
five hourly variables:

    demand (national, MWh/h) | price Norway | price Germany | wind availability | solar availability

Wind and solar are availability factors of the reference region (regional factor 1.00); the other regions are fixed
scalings of the same weather station, so they add no information.

Groups (added one by one in experiment F):
    1 mean            (5)   mean of every variable
    2 std             (5)   standard deviation of every variable
    3 tails           (10)  5 % and 95 % quantile of every variable
    4 persistence     (2)   share of hours inside a run of >= RUN_LEN consecutive hours with
                            (a) low wind AND no sun   (b) high demand
    5 joint           (3)   corr(wind, demand), corr(wind, German price), share of scarcity hours
                            (high demand AND low wind AND no sun)

Thresholds are fixed once from the historical data (2024-2025):
    low wind  = wind AF below its historical 25 % quantile
    no sun    = solar AF below 0.05
    high demand = demand above its historical 75 % quantile

Fast pooling: for every scenario we store SUFFICIENT STATISTICS (counts, sums, sums of squares, cross products,
run counts and a fixed-bin histogram per variable). The statistics of any subset of scenarios are then the SUM of
its rows, and all features follow from that sum. Everything is exact except the quantiles, which are exact up to
the bin width (n_bins bins between the historical min and max of each variable).
"""
from __future__ import annotations
from typing import List
import numpy as np

from optimization.model_data import wind_availability, solar_availability

VAR_NAMES = ["demand", "price_no", "price_de", "wind_af", "solar_af"]
GROUPS = [("mean", 5), ("std", 5), ("tails", 10), ("persistence", 2), ("joint", 3)]
N_FEATURES = sum(n for _, n in GROUPS)


def feature_names() -> List[str]:
    out = [f"mean_{v}" for v in VAR_NAMES] + [f"std_{v}" for v in VAR_NAMES]
    out += [f"q05_{v}" for v in VAR_NAMES] + [f"q95_{v}" for v in VAR_NAMES]
    out += ["share_lowres_runs", "share_highdemand_runs", "corr_wind_demand", "corr_wind_price_de", "share_scarcity"]
    return out


def group_columns(n_groups: int) -> np.ndarray:
    """Column indices of the first n_groups feature groups (cumulative)."""
    return np.arange(sum(n for _, n in GROUPS[:n_groups]))


def to_hourly_vars(raw: np.ndarray) -> np.ndarray:
    """raw [..., 5] (demand, price NO, price DE, wind speed, radiation) -> [..., 5] model variables."""
    raw = np.asarray(raw, float)
    out = raw.copy()
    out[..., 3] = wind_availability(raw[..., 3], 1.0)
    out[..., 4] = solar_availability(raw[..., 4], 1.0)
    return out


def _run_mask(b: np.ndarray, min_len: int) -> np.ndarray:
    """b [N, T] boolean -> [N, T] True where the hour lies in a run of >= min_len consecutive True hours
    (runs are counted within a scenario, no wrap-around)."""
    N, T = b.shape
    out = np.zeros_like(b)
    for n in range(N):
        x = np.concatenate([[0], b[n].astype(np.int8), [0]])
        d = np.diff(x)
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= min_len:
                out[n, s:e] = True
    return out


class Summariser:
    def __init__(self, hist_raw: np.ndarray, run_len: int = 12, n_bins: int = 256,
                 q_lowwind: float = 0.25, sun_threshold: float = 0.05, q_highdemand: float = 0.75):
        """hist_raw [H, 5]: historical hourly observations in the generator's variable order."""
        h = to_hourly_vars(hist_raw[~np.isnan(hist_raw).any(1)])
        self.run_len, self.n_bins = int(run_len), int(n_bins)
        self.thr_wind = float(np.quantile(h[:, 3], q_lowwind))
        self.thr_sun = float(sun_threshold)
        self.thr_demand = float(np.quantile(h[:, 0], q_highdemand))
        lo, hi = h.min(0), h.max(0)
        lo[3:], hi[3:] = 0.0, 1.0
        pad = 1e-9 + 1e-6 * (hi - lo)
        self.edges = np.stack([np.linspace(lo[k] - pad[k], hi[k] + pad[k], n_bins + 1) for k in range(5)])
        # layout of one row of sufficient statistics
        self.D = 1 + 5 + 5 + 2 + 5 * n_bins + 3

    def thresholds(self) -> dict:
        return {"low_wind_af": self.thr_wind, "no_sun_af": self.thr_sun, "high_demand_mwh": self.thr_demand,
                "run_len_h": self.run_len, "n_bins": self.n_bins}

    # ------------------------------------------------------------------ per scenario
    def scenario_stats(self, raw: np.ndarray) -> np.ndarray:
        """raw [N, T, 5] -> [N, D] sufficient statistics (float64)."""
        v = to_hourly_vars(raw)
        N, T, _ = v.shape
        nb = self.n_bins
        S = np.zeros((N, self.D))
        S[:, 0] = T
        S[:, 1:6] = v.sum(1)
        S[:, 6:11] = (v ** 2).sum(1)
        S[:, 11] = (v[:, :, 3] * v[:, :, 0]).sum(1)
        S[:, 12] = (v[:, :, 3] * v[:, :, 2]).sum(1)
        off = 13
        for k in range(5):
            idx = np.clip(np.searchsorted(self.edges[k], v[:, :, k], side="right") - 1, 0, nb - 1)
            for n in range(N):
                S[n, off + k * nb: off + (k + 1) * nb] = np.bincount(idx[n], minlength=nb)
        off += 5 * nb
        low = (v[:, :, 3] < self.thr_wind) & (v[:, :, 4] < self.thr_sun)
        high = v[:, :, 0] > self.thr_demand
        S[:, off] = _run_mask(low, self.run_len).sum(1)
        S[:, off + 1] = _run_mask(high, self.run_len).sum(1)
        S[:, off + 2] = (low & high).sum(1)
        return S

    # ------------------------------------------------------------------ pooled features
    def _quantile(self, hist: np.ndarray, k: int, p: float) -> np.ndarray:
        """hist [B, nb] counts -> [B] quantile p, linear interpolation inside the bin."""
        n = hist.sum(1)
        cum = np.cumsum(hist, 1)
        target = p * n
        j = np.argmax(cum >= target[:, None] - 1e-9, axis=1)
        prev = np.where(j > 0, cum[np.arange(len(j)), j - 1], 0.0)
        cnt = np.maximum(hist[np.arange(len(j)), j], 1e-12)
        frac = np.clip((target - prev) / cnt, 0.0, 1.0)
        e = self.edges[k]
        return e[j] + frac * (e[j + 1] - e[j])

    def features(self, pooled: np.ndarray) -> np.ndarray:
        """pooled [B, D] (sums of scenario_stats rows) -> [B, 25] features."""
        P = np.atleast_2d(pooled)
        n = P[:, 0:1]
        mean = P[:, 1:6] / n
        var = np.maximum(P[:, 6:11] / n - mean ** 2, 0.0)
        std = np.sqrt(var)
        off = 13
        nb = self.n_bins
        q05 = np.stack([self._quantile(P[:, off + k * nb: off + (k + 1) * nb], k, 0.05) for k in range(5)], 1)
        q95 = np.stack([self._quantile(P[:, off + k * nb: off + (k + 1) * nb], k, 0.95) for k in range(5)], 1)
        off += 5 * nb
        pers = P[:, off:off + 2] / n
        cov_wd = P[:, 11] / n[:, 0] - mean[:, 3] * mean[:, 0]
        cov_wp = P[:, 12] / n[:, 0] - mean[:, 3] * mean[:, 2]
        c_wd = cov_wd / np.maximum(std[:, 3] * std[:, 0], 1e-12)
        c_wp = cov_wp / np.maximum(std[:, 3] * std[:, 2], 1e-12)
        scar = P[:, off + 2] / n[:, 0]
        return np.column_stack([mean, std, q05, q95, pers, c_wd, c_wp, scar])

    def summarise(self, raw: np.ndarray) -> np.ndarray:
        """Features of ONE scenario set raw [N, T, 5] (all scenarios pooled) -> [25]."""
        return self.features(self.scenario_stats(raw).sum(0, keepdims=True))[0]
