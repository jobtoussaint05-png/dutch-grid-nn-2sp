"""
Scenario generation (port of the notebook code in the thesis notes) with three additions:
  * n_days adjustable                      -> cfg.n_days
  * extremity factor                       -> cfg.extremity scales the VAR shocks (z-scores), so values land
                                              further in the tails of the historical distribution
  * every month equally represented        -> months are assigned round-robin over the scenarios

Method: values -> normal scores per (month, hour)  ->  VAR(L) on the scores  ->  simulate  ->  empirical
quantile back-transform. NOTE: the back-transform maps onto the HISTORICAL range, so extremity > 1 pushes
scenarios towards (but never beyond) the historical minima/maxima of each (month, hour).
"""
from __future__ import annotations
import os, pickle
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from config import ScenarioConfig
from utils import config_hash, ensure_dir


@dataclass
class ScenarioSet:
    raw: np.ndarray          # [N, T, 5] real values, order = cfg.variables
    times: np.ndarray        # [N, T] datetime64 (UTC) - start of each scenario depends on the assigned month
    months: np.ndarray       # [N] starting month of each scenario
    cfg: ScenarioConfig


class ScenarioGenerator:
    def __init__(self, cfg: ScenarioConfig, cache_dir: str = "results/cache"):
        self.cfg = cfg
        self.vars = list(cfg.variables)
        self._fit(cache_dir)

    # ------------------------------------------------------------------ 1-3: data, normal scores, VAR
    def _load(self) -> pd.DataFrame:
        path = self.cfg.data_path
        if not os.path.exists(path):
            if not self.cfg.use_synthetic_if_missing:
                raise FileNotFoundError(f"{path} not found")
            from scenarios.synthetic_data import make_synthetic_csv
            print(f"[scenarios] WARNING: '{path}' not found -> using SYNTHETIC stand-in data (testing only!)")
            ensure_dir(os.path.dirname(path) or ".")
            make_synthetic_csv(path)
        df = pd.read_csv(path)
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True).dt.tz_localize(None)
        df = df.set_index("datetime_utc").sort_index()
        df = df[~df.index.duplicated()]
        df = df[self.vars].apply(pd.to_numeric, errors="coerce")
        df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
        return df.interpolate(limit=3, limit_area="inside")

    @staticmethod
    def _to_normal(s: pd.Series) -> pd.Series:
        ok = s.notna()
        out = pd.Series(np.nan, index=s.index)
        out[ok] = norm.ppf(rankdata(s[ok]) / (ok.sum() + 1))
        return out

    def _fit(self, cache_dir: str):
        c = self.cfg
        key = config_hash({"path": c.data_path, "mtime": os.path.getmtime(c.data_path) if os.path.exists(c.data_path) else 0,
                           "vars": c.variables, "lags": c.lags, "ridge": c.ridge})
        cache = os.path.join(ensure_dir(cache_dir), f"var_{key}.pkl")
        if os.path.exists(cache):
            with open(cache, "rb") as f:
                self.df, self.B, self.Sigma, self.reference = pickle.load(f)
            return
        df = self._load()
        keys = [df.index.month, df.index.hour]
        Z = pd.DataFrame({v: df[v].groupby(keys).transform(self._to_normal) for v in self.vars})
        reference = {(m, h): {v: np.sort(sub[v].dropna().values) for v in self.vars}
                     for (m, h), sub in df.groupby(keys)}
        Y = Z.values
        L = c.lags
        T, k = Y.shape
        X = np.hstack([Y[L - j:T - j] for j in range(1, L + 1)])
        Yt = Y[L:]
        ok = ~(np.isnan(X).any(axis=1) | np.isnan(Yt).any(axis=1))
        X, Yt = X[ok], Yt[ok]
        B = np.linalg.solve(X.T @ X + c.ridge * np.eye(X.shape[1]), X.T @ Yt)
        Sigma = np.cov((Yt - X @ B).T)
        self.df, self.B, self.Sigma, self.reference = df, B, Sigma, reference
        with open(cache, "wb") as f:
            pickle.dump((df, B, Sigma, reference), f)
        print(f"[scenarios] VAR fitted on {ok.sum()} hourly observations ({df.index.min()} .. {df.index.max()})")

    # ------------------------------------------------------------------ 4: simulation
    def _simulate_z(self, n_steps: int, n_scen: int, extremity: float, rng) -> np.ndarray:
        L, k = self.cfg.lags, len(self.vars)
        chol = np.linalg.cholesky(self.Sigma + 1e-9 * np.eye(k))
        z = np.zeros((n_scen, n_steps + L, k))
        for t in range(L, n_steps + L):
            hist = z[:, t - L:t, :][:, ::-1, :].reshape(n_scen, L * k)      # lag1, lag2, ... (matches estimation)
            shock = rng.standard_normal((n_scen, k)) @ chol.T
            z[:, t, :] = np.clip(hist @ self.B + extremity * shock, -4, 4)   # <-- extremity factor
        return z[:, L:, :]

    def _to_real(self, z: np.ndarray, times: np.ndarray) -> np.ndarray:
        u = norm.cdf(z)
        out = np.zeros_like(z)
        ts = pd.DatetimeIndex(times.ravel())
        M, H = ts.month.values.reshape(times.shape), ts.hour.values.reshape(times.shape)
        for m in np.unique(M):
            for h in range(24):
                mask = (M == m) & (H == h)
                if not mask.any():
                    continue
                ref = self.reference[(int(m), h)]
                for i, v in enumerate(self.vars):
                    out[mask, i] = np.quantile(ref[v], u[mask, i])
        return out

    # ------------------------------------------------------------------ 5: month assignment
    def _assign_months(self, n: int, rng) -> np.ndarray:
        base = np.tile(np.arange(1, 13), n // 12)
        rest = rng.choice(np.arange(1, 13), size=n % 12, replace=False)
        months = np.concatenate([base, rest]).astype(int)
        if n % 12:
            print(f"[scenarios] n_scenarios={n} is not a multiple of 12: months cannot be exactly equal "
                  f"(differ by at most 1 scenario)")
        rng.shuffle(months)
        return months

    # ------------------------------------------------------------------ public API
    def generate(self, n_scenarios: int | None = None, n_days: int | None = None,
                 extremity: float | None = None, seed: int | None = None) -> ScenarioSet:
        c = self.cfg
        N = c.n_scenarios if n_scenarios is None else n_scenarios
        D = c.n_days if n_days is None else n_days
        ext = c.extremity if extremity is None else extremity
        rng = np.random.default_rng(c.seed if seed is None else seed)
        T = 24 * D if c.debug_horizon_hours is None else min(24 * D, c.debug_horizon_hours)
        months = self._assign_months(N, rng)
        starts = []
        for m in months:
            dim = pd.Period(f"{c.reference_year}-{m:02d}").days_in_month
            day = int(rng.integers(1, max(1, dim - D + 1) + 1))
            starts.append(pd.Timestamp(year=c.reference_year, month=int(m), day=day))
        times = np.stack([pd.date_range(s, periods=T, freq="h").values for s in starts])
        z = self._simulate_z(c.burn_in_hours + T, N, ext, rng)[:, c.burn_in_hours:, :]
        return ScenarioSet(raw=self._to_real(z, times), times=times, months=months, cfg=c)

    # ------------------------------------------------------------------ optional validation
    def validate(self, n: int = 200):
        s = self.generate(n_scenarios=n, seed=self.cfg.seed + 1)
        flat = pd.DataFrame(s.raw.reshape(-1, len(self.vars)), columns=self.vars)
        print("--- measured correlation ---\n", self.df.corr().round(2))
        print("--- generated correlation ---\n", flat.corr().round(2))
        print("--- autocorrelation lag1 / lag24 (measured / generated) ---")
        for i, v in enumerate(self.vars):
            row = []
            for lag in (1, 24):
                g = self.df[v].autocorr(lag)
                gen = np.nanmean([pd.Series(s.raw[k, :, i]).autocorr(lag) for k in range(n)])
                row.append(f"lag {lag}: {g:.2f} / {gen:.2f}")
            print(f"{v:30s}", "  ".join(row))
