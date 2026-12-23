"""
NN-E with a hand-made summary and the horizon as input (thesis Sec. 3.3):

    q_hat(x, Xi) = y_mean + y_std * Phi_E( x / x_ub ,  standardised s(Xi) ,  T / T_max )

q_hat is the expected second-stage cost PER HOUR of scenario set Xi (N scenarios of T hours).
Only Phi_E exists (no encoder): s(Xi) and T are constants in the MILP and are folded into the first-layer bias.

Training data are SPARSE: every plan s has its own horizon T_s and its own list of scenarios (from the pool of
that horizon), each solved separately -> Q_T(x_s, xi). A training ROW is (plan, subset of its scenarios):
    input  = x_s, s(subset), T_s          target = mean over the subset of Q_T / T_s
For every plan the full list and up to `n_subsets` random subsets (size log-uniform in 1..N_s, duplicates removed)
are used. Rows are weighted so that every PLAN has the same total weight (plans with many scenarios would otherwise
dominate). Validation / test always use the plan's FULL list.
"""
from __future__ import annotations
import copy, time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

from ml.summary import Summariser, group_columns


# ================================================================================================ rows
@dataclass
class PlanData:
    """X [S, n_x]; T [S] horizon per plan; idx [S, Nmax] pool index (-1 = padding); Q [S, Nmax] cost of the whole
    horizon of that scenario (NaN = failed / not accepted)."""
    X: np.ndarray
    T: np.ndarray
    idx: np.ndarray
    Q: np.ndarray

    def subset(self, rows) -> "PlanData":
        rows = np.asarray(rows)
        return PlanData(self.X[rows], self.T[rows], self.idx[rows], self.Q[rows])

    def valid(self) -> np.ndarray:
        return (self.idx >= 0) & np.isfinite(self.Q)

    def plan_cost_per_hour(self) -> np.ndarray:
        v = self.valid()
        return np.where(v, self.Q, 0.0).sum(1) / np.maximum(v.sum(1), 1) / self.T


@dataclass
class Rows:
    x: np.ndarray        # [M, n_x]
    f: np.ndarray        # [M, 25] raw (unstandardised) summary features
    t: np.ndarray        # [M] hours
    y: np.ndarray        # [M] cost per hour
    plan: np.ndarray     # [M] plan index
    full: np.ndarray     # [M] True = the plan's full scenario list
    w: np.ndarray        # [M] weight (sum over a plan = 1)

    def take(self, m) -> "Rows":
        return Rows(*(a[m] for a in (self.x, self.f, self.t, self.y, self.plan, self.full, self.w)))


def build_rows(data: PlanData, stats: Dict[int, np.ndarray], sm: Summariser, n_subsets: int, seed: int) -> Rows:
    """stats[T]: [pool size, D] sufficient statistics of the pool of horizon T."""
    rng = np.random.default_rng(seed)
    valid = data.valid()
    xs, pooled, ts, ys, ps, fulls, feats = [], [], [], [], [], [], []
    for s in range(len(data.X)):
        ids, q = data.idx[s][valid[s]], data.Q[s][valid[s]]
        N = len(ids)
        if N == 0:
            continue
        T = int(data.T[s])
        st = stats[T][ids]
        subsets = {tuple(range(N))}
        for _ in range(n_subsets):
            if N == 1:
                break
            k = int(round(np.exp(rng.uniform(0.0, np.log(N)))))
            subsets.add(tuple(sorted(rng.choice(N, size=max(1, min(k, N)), replace=False).tolist())))
        for sub in sorted(subsets, key=len, reverse=True):
            sub = list(sub)
            xs.append(data.X[s]); pooled.append(st[sub].sum(0)); ts.append(T)
            ys.append(q[sub].mean() / T); ps.append(s); fulls.append(len(sub) == N)
        if len(pooled) >= 4096:                       # features in chunks (the histograms are large)
            feats.append(sm.features(np.array(pooled))); pooled = []
    if pooled:
        feats.append(sm.features(np.array(pooled)))
    ps = np.array(ps)
    cnt = np.bincount(ps, minlength=len(data.X)).astype(float)
    f = np.vstack(feats)
    return Rows(np.array(xs), f, np.array(ts, float), np.array(ys), ps, np.array(fulls), 1.0 / cnt[ps])


# ================================================================================================ network
def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


@dataclass
class NNTScalers:
    x_scale: np.ndarray
    cols: np.ndarray           # summary columns used (feature groups)
    f_mean: np.ndarray
    f_std: np.ndarray
    t_max: float
    y_mean: float
    y_std: float

    def inputs(self, X, F, T) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        F = np.atleast_2d(np.asarray(F, float))[:, self.cols]
        if F.shape[0] == 1 and X.shape[0] > 1:
            F = np.repeat(F, X.shape[0], 0)
        T = np.broadcast_to(np.asarray(T, float).reshape(-1, 1), (X.shape[0], 1))
        return np.hstack([X / self.x_scale, (F - self.f_mean) / self.f_std, T / self.t_max])

    def constant_part(self, F, T) -> np.ndarray:
        """Scaled [summary, T] part of the input of ONE scenario set (constant in the MILP)."""
        f = (np.asarray(F, float)[self.cols] - self.f_mean) / self.f_std
        return np.concatenate([f, [float(T) / self.t_max]])


class NNT(nn.Module):
    def __init__(self, n_in: int, hidden: List[int]):
        super().__init__()
        self.hidden = list(hidden)
        self.net = mlp([n_in] + list(hidden) + [1])

    def forward(self, z):
        return self.net(z).squeeze(-1)

    def export_weights(self):
        return [(m.weight.detach().double().numpy(), m.bias.detach().double().numpy())
                for m in self.net if isinstance(m, nn.Linear)]


@dataclass
class NNTTrainCfg:
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 300
    patience: int = 40
    val_fraction: float = 0.1
    seed: int = 0
    threads: int = 4


def train_nnt(rows: Rows, n_plans: int, x_ub: np.ndarray, n_groups: int, hidden: List[int], t_max: float,
              cfg: NNTTrainCfg):
    """rows: built from the TRAINING plans only. 10 % of the PLANS are split off for early stopping."""
    torch.set_num_threads(cfg.threads)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    plans = np.unique(rows.plan)
    val_plans = rng.choice(plans, size=max(2, int(round(cfg.val_fraction * len(plans)))), replace=False)
    is_val = np.isin(rows.plan, val_plans)
    tr, va = rows.take(~is_val), rows.take(is_val & rows.full)
    cols = group_columns(n_groups)
    fm, fs = tr.f[:, cols].mean(0), tr.f[:, cols].std(0)
    fs = np.where(fs < 1e-9, 1.0, fs)
    ym, ysd = float(np.average(tr.y, weights=tr.w)), float(np.sqrt(np.cov(tr.y, aweights=tr.w)) + 1e-9)
    sc = NNTScalers(np.maximum(np.asarray(x_ub, float), 1.0), cols, fm, fs, float(t_max), ym, ysd)
    Ztr = torch.as_tensor(sc.inputs(tr.x, tr.f, tr.t), dtype=torch.float32)
    Ytr = torch.as_tensor((tr.y - ym) / ysd, dtype=torch.float32)
    Wtr = torch.as_tensor(tr.w / tr.w.mean(), dtype=torch.float32)
    Zva = torch.as_tensor(sc.inputs(va.x, va.f, va.t), dtype=torch.float32)
    Yva = torch.as_tensor((va.y - ym) / ysd, dtype=torch.float32)
    model = NNT(Ztr.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(5, cfg.patience // 3))
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    hist = {"train": [], "val": []}
    t0 = time.perf_counter()
    M = len(Ytr)
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(M))
        tl = 0.0
        for i in range(0, M, cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = (Wtr[b] * (model(Ztr[b]) - Ytr[b]) ** 2).mean()
            loss.backward()
            opt.step()
            tl += loss.item() * len(b) / M
        model.eval()
        with torch.no_grad():
            vl = float(((model(Zva) - Yva) ** 2).mean())
        sched.step(vl)
        hist["train"].append(tl); hist["val"].append(vl)
        if vl < best - 1e-9:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if cfg.patience and bad >= cfg.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    hist.update(train_time=time.perf_counter() - t0, epochs_run=len(hist["train"]), best_val=float(best),
                n_rows=int(M), n_val_plans=int(len(val_plans)))
    return model, sc, hist


@torch.no_grad()
def predict(model: NNT, sc: NNTScalers, X, F, T) -> np.ndarray:
    """Predicted cost per hour (EUR/h). F: [25] (one set for all X) or [len(X), 25]; T scalar or [len(X)]."""
    z = torch.as_tensor(sc.inputs(X, F, T), dtype=torch.float32)
    return model(z).numpy() * sc.y_std + sc.y_mean


def regression_metrics(pred, true, prefix="") -> dict:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    ok = ~(np.isnan(pred) | np.isnan(true))
    p, t = pred[ok], true[ok]
    if len(t) == 0:
        return {f"{prefix}n": 0}
    err = p - t
    ss = ((t - t.mean()) ** 2).sum()
    return {f"{prefix}rel_mae_pct": float(100 * np.abs(err).mean() / max(np.abs(t).mean(), 1e-9)),
            f"{prefix}mape_pct": float(100 * np.mean(np.abs(err) / np.maximum(np.abs(t), 1e-9))),
            f"{prefix}r2": float(1 - (err ** 2).sum() / ss) if ss > 0 else float("nan"),
            f"{prefix}bias_pct": float(100 * err.mean() / max(np.abs(t).mean(), 1e-9)),
            f"{prefix}n": int(ok.sum())}


def save_model(path: str, model: NNT, sc: NNTScalers, extra: Optional[dict] = None):
    torch.save({"state": model.state_dict(), "hidden": model.hidden, "n_in": model.net[0].in_features,
                "scalers": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(sc).items()},
                **(extra or {})}, path)


def load_model(path: str):
    ck = torch.load(path, weights_only=False)
    model = NNT(ck["n_in"], ck["hidden"])
    model.load_state_dict(ck["state"]); model.eval()
    s = ck["scalers"]
    sc = NNTScalers(np.array(s["x_scale"]), np.array(s["cols"], dtype=int), np.array(s["f_mean"]),
                    np.array(s["f_std"]), s["t_max"], s["y_mean"], s["y_std"])
    return model, sc
