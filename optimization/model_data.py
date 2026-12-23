"""
Grid parameters (Netherlands, 4 regions) and conversion of raw scenario variables into model inputs.

UNITS (consistent everywhere): power in MW, energy in MWh, time step = 1 hour (so MW == MWh per hour),
money in EUR, prices in EUR/MWh.

!!! All numbers below are rough public-knowledge estimates (see comments). They are meant to be
!!! realistic in order of magnitude. Adjust them freely - everything downstream follows.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from config import GridConfig

REGIONS = ["North", "East", "South", "West"]          # N: Fr,Gr,Dr | E: Ov,Gld,Ut,Fl | S: Zl,Lb,NB | W: NH,ZH
TECHS = ["wind", "solar", "gas", "coal", "nuclear"]
DISPATCHABLE = ["gas", "coal", "nuclear"]
IMPORT_SOURCES = ["Norway", "Germany"]
R, I = len(REGIONS), len(TECHS)
DISP_IDX = [TECHS.index(t) for t in DISPATCHABLE]
WIND, SOLAR = TECHS.index("wind"), TECHS.index("solar")

# ---------------------------------------------------------------- per-technology data (one "generator" = one unit)
#                           wind      solar      gas        coal       nuclear
UNIT_MW = np.array([        3.5,      0.0004,    400.0,     600.0,     500.0])    # wind turbine / 400 Wp panel / avg CCGT / coal unit / reactor
CAPEX_PER_KW = np.array([   1500.0,   700.0,     1000.0,    1800.0,    6000.0])   # EUR/kW  (wind onshore+offshore mix, utility PV, CCGT, USC coal, nuclear)
LIFETIME_Y = np.array([     25,       25,        30,        40,        60])
OP_COST = np.array([        3.0,      0.0,       90.0,      97.0,      12.0])     # EUR/MWh: gas 35EUR/MWh_th /0.55 + 0.37tCO2*70 + vOM ; coal 12/0.4+0.9*70+vOM ; nuclear fuel+vOM
STARTUP_PER_MW = np.array([ 0.0,      0.0,       50.0,      70.0,      100.0])    # EUR per MW started
MIN_UP = np.array([         0,        0,         4,         8,         12])       # hours
MIN_DOWN = np.array([       0,        0,         2,         8,         12])
RAMP = np.array([           1.0,      1.0,       0.50,      0.25,      0.05])     # fraction of installed capacity per hour (optional)

# regional investment cost multipliers (land / grid-connection differences), [region x tech]
INV_REGION_MULT = np.array([
    [1.00, 1.00, 1.00, 1.00, 1.00],   # North
    [1.00, 1.00, 1.00, 1.00, 1.00],   # East
    [1.00, 1.00, 1.00, 1.00, 1.00],   # South
    [1.05, 1.10, 1.05, 1.05, 1.05],   # West (expensive land)
])

# ---------------------------------------------------------------- existing installed capacity [MW] per region and tech
#                 wind    solar   gas     coal    nuclear
EXISTING_MW = np.array([
    [ 2800.,  2000., 2900., 1560.,    0.],   # North: Gemini+Eemshaven wind parks, Magnum CCGT, RWE Eemshaven coal
    [ 1800.,  7600., 3200.,    0.,    0.],   # East : Flevoland wind, large PV share
    [ 2200.,  7200., 3200.,  600.,  485.],   # South: Borssele offshore, Clauscentrale, Amer, Borssele nuclear
    [ 3200.,  8200., 5000., 1070.,    0.],   # West : HKZ/Egmond offshore, Maasvlakte MPP3, Rotterdam/Amsterdam CCGTs
])  # ~10 GW wind, ~25 GW PV, ~14 GW gas, ~3.2 GW coal, 0.5 GW nuclear (NL 2024, approximate)

# ---------------------------------------------------------------- regional factors
DEMAND_SHARE = np.array([0.09, 0.27, 0.26, 0.38])      # share of national demand (population + industry), sums to 1
WIND_REGION_FACTOR = np.array([1.15, 1.00, 0.95, 1.20])   # applied to the (De Bilt) wind speed BEFORE the power curve
SOLAR_REGION_FACTOR = np.array([0.97, 1.00, 1.03, 1.00])  # applied to the PV availability factor
PEAK_NATIONAL_DEMAND_MW = 19000.0                       # used only for the sampling upper bounds

# ---------------------------------------------------------------- wind / solar conversion constants
WIND_SHEAR = 1.55          # 10 m (KNMI De Bilt) -> ~100 m hub height (power law, alpha ~0.19)
CUT_IN, RATED_V, CUT_OUT = 3.0, 12.0, 25.0     # m/s
PV_PERF_RATIO = 0.85       # performance ratio (temperature, inverter, soiling)
PV_STC_IRRADIANCE = 1000.0 # W/m2 at which a panel delivers its rated power

# ---------------------------------------------------------------- storage (existing + fixed power limits)
EXISTING_STORAGE_MWH = np.array([100., 300., 200., 400.])
STORAGE_POWER_CH = np.array([500., 1000., 800., 1200.])      # MW, fixed limit (not an investment decision)
STORAGE_POWER_DIS = np.array([500., 1000., 800., 1200.])
STORAGE_CAPEX_PER_KWH = 250.0                                # EUR/kWh Li-ion
STORAGE_LIFETIME_Y = 15
ETA_CH, ETA_DIS = 0.92, 0.92

# ---------------------------------------------------------------- network
# (from_region, to_region, capacity MW) - fully connected 4-node network
LINES: List[Tuple[int, int, float]] = [
    (0, 1, 3000.), (0, 2, 1500.), (0, 3, 2500.),
    (1, 2, 3500.), (1, 3, 4000.), (2, 3, 3500.),
]
# imports: Norway -> North (NorNed, 700 MW) ; Germany -> East (several 380 kV links)
IMPORT_REGION = {0: 0, 1: 1}          # source index -> region index
IMPORT_CAP = np.array([700., 4000.])


@dataclass
class GridParams:
    n_days: int
    T: int
    unit_mw: np.ndarray
    existing: np.ndarray           # [R,I] number of existing generators (integers)
    existing_storage: np.ndarray   # [R] MWh
    cinv: np.ndarray               # [R,I] EUR per generator for the modelled period
    cinv_storage: np.ndarray       # [R] EUR per MWh for the modelled period
    cop: np.ndarray                # [I]  EUR/MWh
    csu: np.ndarray                # [I]  EUR per start-up of one generator
    min_up: np.ndarray
    min_down: np.ndarray
    ramp: np.ndarray
    lines: List[Tuple[int, int, float]]
    import_region: Dict[int, int]
    import_cap: np.ndarray
    p_ch: np.ndarray
    p_dis: np.ndarray
    eta_ch: float
    eta_dis: float
    demand_share: np.ndarray
    wind_factor: np.ndarray
    solar_factor: np.ndarray
    c_ls: float
    c_rs: float
    rho: float
    use_ramping: bool
    integer_startups: bool
    x_ub: np.ndarray               # [R,I] upper bound new generators
    xs_ub: np.ndarray              # [R]   upper bound new storage (MWh)

    # x vector layout used by the neural network: [X (R*I, region-major), XS (R)]
    @property
    def n_x(self) -> int:
        return R * I + R

    def x_names(self) -> List[str]:
        return [f"X_{r}_{t}" for r in REGIONS for t in TECHS] + [f"XS_{r}" for r in REGIONS]

    def x_upper(self) -> np.ndarray:
        return np.concatenate([self.x_ub.ravel(), self.xs_ub])

    def split_x(self, x: np.ndarray):
        return x[: R * I].reshape(R, I), x[R * I:]

    def invest_cost(self, x: np.ndarray) -> float:
        X, XS = self.split_x(np.asarray(x, dtype=float))
        return float((self.cinv * X).sum() + (self.cinv_storage * XS).sum())


def annuity(capex: float, rate: float, years: float) -> float:
    return capex * rate / (1.0 - (1.0 + rate) ** (-years)) if rate > 0 else capex / years


def build_grid_params(g: GridConfig, n_days: int, horizon: int | None = None) -> GridParams:
    """Builds all parameters. Investment costs are annualised (lifetime + interest) and then scaled by
    n_days/365 so that they are comparable with the operating cost of the n_days that are simulated."""
    frac = n_days / 365.0
    capex_unit = UNIT_MW * 1000.0 * CAPEX_PER_KW                       # EUR per generator
    ann = np.array([annuity(capex_unit[i], g.interest_rate, LIFETIME_Y[i]) for i in range(I)])
    cinv = INV_REGION_MULT * ann[None, :] * frac
    cinv_s = annuity(STORAGE_CAPEX_PER_KWH * 1000.0, g.interest_rate, STORAGE_LIFETIME_Y) * frac

    existing = np.rint(EXISTING_MW / UNIT_MW[None, :]) * (not g.no_existing_capacity)
    csu = STARTUP_PER_MW * UNIT_MW

    peak_reg = PEAK_NATIONAL_DEMAND_MW * DEMAND_SHARE
    mean_af = np.array([0.30, 0.12, 1.0, 1.0, 1.0])                    # rough average availability, for the bounds only
    x_ub = np.ceil(g.ub_multiplier * peak_reg[:, None] / (UNIT_MW[None, :] * mean_af[None, :]))
    xs_ub = g.ub_multiplier * g.ub_storage_hours * peak_reg
    if g.max_new_nuclear is not None:
        nuc = TECHS.index("nuclear")
        x_ub[:, nuc] = np.minimum(x_ub[:, nuc], np.floor(g.max_new_nuclear))
    if g.max_new_storage_mwh is not None:
        xs_ub = np.minimum(xs_ub, g.max_new_storage_mwh)

    return GridParams(
        n_days=n_days, T=24 * n_days if horizon is None else horizon, unit_mw=UNIT_MW.copy(), existing=existing,
        existing_storage=EXISTING_STORAGE_MWH.copy() * (not g.no_existing_capacity), cinv=cinv, cinv_storage=np.full(R, cinv_s),
        cop=OP_COST.copy(), csu=csu, min_up=MIN_UP.copy(), min_down=MIN_DOWN.copy(), ramp=RAMP.copy(),
        lines=list(LINES), import_region=dict(IMPORT_REGION), import_cap=IMPORT_CAP.copy(),
        p_ch=STORAGE_POWER_CH.copy(), p_dis=STORAGE_POWER_DIS.copy(), eta_ch=ETA_CH, eta_dis=ETA_DIS,
        demand_share=DEMAND_SHARE.copy(), wind_factor=WIND_REGION_FACTOR.copy(), solar_factor=SOLAR_REGION_FACTOR.copy(),
        c_ls=g.load_shedding_cost, c_rs=g.renewable_shortfall_cost, rho=g.min_renewable_share,
        use_ramping=g.use_ramping, integer_startups=g.integer_startups, x_ub=x_ub, xs_ub=xs_ub,
    )


# ====================================================================================== scenario conversion
def wind_availability(speed_ms: np.ndarray, region_factor: float) -> np.ndarray:
    """Availability factor (0..1) of a turbine: regional factor and hub-height shear on the measured speed,
    then a cubic power curve (cut-in 3, rated 12, cut-out 25 m/s)."""
    v = speed_ms * WIND_SHEAR * region_factor
    af = np.where(v < CUT_IN, 0.0, np.where(v < RATED_V, (v**3 - CUT_IN**3) / (RATED_V**3 - CUT_IN**3), 1.0))
    return np.where(v >= CUT_OUT, 0.0, af)


def solar_availability(rad_j_cm2: np.ndarray, region_factor: float) -> np.ndarray:
    """Availability factor of a PV panel. Hourly radiation [J/cm2/h] -> mean irradiance [W/m2]:
    J/cm2 * 1e4 cm2/m2 / 3600 s = 2.778 W/m2 per J/cm2."""
    irr = rad_j_cm2 * 1e4 / 3600.0
    return np.clip(PV_PERF_RATIO * irr / PV_STC_IRRADIANCE * region_factor, 0.0, 1.0)


class ScenarioInputs:
    """Model-ready scenario data. Shapes: demand/wind_af/solar_af [N,T,R]; price [N,T,K]; raw [N,T,5]."""

    def __init__(self, raw: np.ndarray, grid: GridParams, var_order: List[str]):
        # var_order is expected as: demand, price_norway, price_germany, wind, solar
        self.raw = raw
        N, T, _ = raw.shape
        self.N, self.T = N, T
        dem, pno, pde, wsp, rad = (raw[:, :, k] for k in range(5))
        self.demand = dem[:, :, None] * grid.demand_share[None, None, :]
        self.wind_af = np.stack([wind_availability(wsp, grid.wind_factor[r]) for r in range(R)], axis=2)
        self.solar_af = np.stack([solar_availability(rad, grid.solar_factor[r]) for r in range(R)], axis=2)
        self.price = np.stack([pno, pde], axis=2)

    def features(self, mode: str = "raw") -> np.ndarray:
        """Flattened scenario vector xi per scenario -> [N, n_features] (input of the neural network)."""
        if mode == "raw":
            return self.raw.reshape(self.N, -1)
        if mode == "processed":
            parts = [self.demand, self.wind_af, self.solar_af, self.price]
            return np.concatenate([p.reshape(self.N, -1) for p in parts], axis=1)
        raise ValueError(f"unknown scenario_features '{mode}'")

    def subset(self, idx) -> "ScenarioInputs":
        out = object.__new__(ScenarioInputs)
        for k in ("raw", "demand", "wind_af", "solar_af", "price"):
            setattr(out, k, getattr(self, k)[idx])
        out.N, out.T = out.raw.shape[0], out.raw.shape[1]
        return out


def grid_fingerprint(grid: GridParams) -> str:
    """Hash of all numeric grid data - part of the data-cache key so edits to parameters invalidate old data."""
    import hashlib
    h = hashlib.md5()
    for k, v in sorted(vars(grid).items()):
        h.update(k.encode())
        h.update(repr(v).encode() if isinstance(v, (list, dict)) else np.ascontiguousarray(np.asarray(v, dtype=float)).tobytes())
    return h.hexdigest()[:10]
