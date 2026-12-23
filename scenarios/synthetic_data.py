"""
STAND-IN for the real KNMI/ENTSO-E CSV, only used when `data_path` does not exist and
`use_synthetic_if_missing=True`. It mimics seasonality, daily cycles and cross-correlations roughly
so the whole pipeline can be tested. DO NOT use for thesis results - point `data_path` at the real file.
"""
import numpy as np
import pandas as pd


def make_synthetic_csv(path: str, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h")
    n = len(idx)
    hour, doy = idx.hour.values, idx.dayofyear.values
    season = np.cos(2 * np.pi * (doy - 15) / 365.0)          # +1 in winter, -1 in summer

    def ar1(phi, scale):
        e = rng.standard_normal(n) * scale
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x

    wind_noise = ar1(0.97, 0.25)
    wind = np.clip(4.2 + 1.0 * season + wind_noise * 1.6 + 0.3 * np.sin(2 * np.pi * hour / 24), 0.2, None)
    sun_el = np.clip(np.sin(np.pi * (hour - 5.5) / 14.0), 0, None) * (0.55 - 0.45 * season)
    cloud = np.clip(0.65 + ar1(0.95, 0.12) * 0.5, 0.05, 1.0)
    solar = 330.0 * sun_el * cloud                              # J/cm2 per hour
    demand = (13500 + 1800 * season + 2200 * np.sin(np.pi * (hour - 5) / 15.0).clip(0, None)
              - 1500 * (idx.dayofweek.values >= 5) + ar1(0.95, 120.0))
    p_de = (75 + 25 * season + 18 * (demand - 13500) / 2500 - 5.0 * (wind - 4.2) - 0.05 * solar
            + ar1(0.93, 4.0) + rng.standard_normal(n) * 4)
    p_no = 0.6 * p_de + 25 + ar1(0.98, 1.0)
    df = pd.DataFrame({
        "datetime_utc": idx.strftime("%Y-%m-%d %H:%M:%S"),
        "electricity_demand_mwh": demand,
        "price_norway_eur_mwh_2025": np.clip(p_no, 5, None),
        "price_germany_eur_mwh_2025": p_de,
        "wind_speed_ms": wind,
        "solar_radiation_j_cm2": np.clip(solar, 0, None),
    })
    df.to_csv(path, index=False)
