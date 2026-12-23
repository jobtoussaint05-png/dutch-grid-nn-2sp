"""
NN-E surrogate (Neur2SP, Dumouchelle et al. 2022): predicts the EXPECTED second-stage cost of a SET of scenarios.

    each 2-day window xi_k (F numbers) --Psi1--> (d1)  --mean over the set-->  (d1)  --Psi2-->  xi_lambda (d2)
    [ x / x_ub (n_x) | xi_lambda (d2) ]  --Phi_E (ReLU)-->  standardised mean cost of one window

Only Phi_E is embedded in the MILP (one copy); xi_lambda is computed beforehand and becomes a constant.

Training data is a SPARSE table: every plan s was solved on its own random list of windows W_s (variable
length). A training example = (plan s, random subset of W_s, mean cost over that subset); the subset size K is
drawn log-uniformly per mini-batch, so the network sees small and large sets.
"""
from __future__ import annotations
import copy, time
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn


# ================================================================================================ network
def mlp(sizes, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


@dataclass
class NNEArch:
    enc_hidden: int = 128          # hidden width of Psi1 / Psi2 (not embedded -> free)
    d1: int = 64                   # per-window embedding size
    d2: int = 16                   # scenario-set fingerprint size (xi_lambda)
    use_psi2: bool = True          # False: xi_lambda = mean of Psi1 directly (d2 = d1)
    phi_hidden: List[int] = field(default_factory=lambda: [32, 32])   # Phi_E hidden layers (-> binaries in the MILP)


class NNE(nn.Module):
    def __init__(self, n_x: int, n_feat: int, arch: NNEArch):
        super().__init__()
        self.arch = arch
        self.psi1 = mlp([n_feat, arch.enc_hidden, arch.d1], last_act=True)
        d2 = arch.d2 if arch.use_psi2 else arch.d1
        self.psi2 = mlp([arch.d1, arch.enc_hidden, d2]) if arch.use_psi2 else nn.Identity()
        self.phi_e = mlp([n_x + d2] + list(arch.phi_hidden) + [1])
        self.n_x, self.d2 = n_x, d2

    def embed_set(self, feat, mask=None):
        """feat: B x K x F (scaled windows), mask: B x K (1 = real window). Returns B x d2."""
        e = self.psi1(feat)
        if mask is None:
            e = e.mean(1)
        else:
            e = (e * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)
        return self.psi2(e)

    def phi(self, x_scaled, lam):
        return self.phi_e(torch.cat([x_scaled, lam], dim=1)).squeeze(-1)

    def forward(self, x_scaled, feat, mask=None):
        return self.phi(x_scaled, self.embed_set(feat, mask))

    def export_phi_weights(self):
        """(W, b) of every linear layer of Phi_E - same format as SurrogateNet.export_weights()."""
        return [(m.weight.detach().double().numpy(), m.bias.detach().double().numpy())
                for m in self.phi_e if isinstance(m, nn.Linear)]

    def n_phi_neurons(self) -> int:
        return int(sum(self.arch.phi_hidden))


@dataclass
class NNEScalers:
    x_scale: np.ndarray            # x / x_scale (upper bounds) -> [0, 1]
    f_mean: np.ndarray
    f_std: np.ndarray
    y_mean: float                  # mean cost of one window (EUR)
    y_std: float

    def x(self, X):  return np.asarray(X, float) / self.x_scale
    def f(self, F):  return (np.asarray(F, float) - self.f_mean) / self.f_std


# ================================================================================================ data
@dataclass
class SparseData:
    """X [S, n_x]; W [S, Kmax] window indices (-1 = padding); Q [S, Kmax] cost of that window; lens [S]."""
    X: np.ndarray
    W: np.ndarray
    Q: np.ndarray
    lens: np.ndarray

    def subset(self, idx) -> "SparseData":
        idx = np.asarray(idx)
        kmax = int(self.lens[idx].max())
        return SparseData(self.X[idx], self.W[idx, :kmax], self.Q[idx, :kmax], self.lens[idx])

    def plan_means(self) -> np.ndarray:
        valid = self.W >= 0
        return np.nansum(np.where(valid, self.Q, 0.0), axis=1) / np.maximum(valid.sum(1), 1)


def _batch(data: SparseData, b, K: Optional[int], F_t, sc: NNEScalers, rng):
    """Mini-batch for plans b. K=None -> each plan's FULL window list (deterministic)."""
    W, Q, lens = data.W[b], data.Q[b], data.lens[b]
    valid = (W >= 0) & ~np.isnan(Q)
    if K is None:
        sel_w, sel_q, mask = W, Q, valid
    else:
        keys = rng.random(W.shape)
        keys[~valid] = 2.0
        order = np.argsort(keys, axis=1)
        k_s = np.minimum(K, valid.sum(1))
        Kb = int(k_s.max())
        order = order[:, :Kb]
        sel_w = np.take_along_axis(W, order, 1)
        sel_q = np.take_along_axis(Q, order, 1)
        mask = np.arange(Kb)[None, :] < k_s[:, None]
    y = np.where(mask, sel_q, 0.0).sum(1) / np.maximum(mask.sum(1), 1)
    feat = F_t[torch.as_tensor(np.where(mask, sel_w, 0), dtype=torch.long)]
    return (torch.as_tensor(sc.x(data.X[b]), dtype=torch.float32), feat,
            torch.as_tensor(mask, dtype=torch.float32),
            torch.as_tensor((y - sc.y_mean) / sc.y_std, dtype=torch.float32), y)


# ================================================================================================ training
@dataclass
class NNETrainCfg:
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 300
    min_steps_per_epoch: int = 20
    patience: int = 40
    k_min: int = 4                 # subset sizes drawn log-uniformly in [k_min, k_cap]
    k_cap: int = 256
    val_fraction: float = 0.1
    seed: int = 0
    verbose: bool = False


def make_scalers(train: SparseData, F_pool: np.ndarray, x_ub: np.ndarray) -> NNEScalers:
    fm, fs = F_pool.mean(0), F_pool.std(0)
    fs = np.where(fs < 1e-8, 1.0, fs)
    ym = train.plan_means()
    return NNEScalers(x_scale=np.maximum(x_ub, 1.0), f_mean=fm, f_std=fs,
                      y_mean=float(ym.mean()), y_std=float(ym.std() + 1e-9))


def train_nne(data: SparseData, F_pool: np.ndarray, x_ub: np.ndarray, arch: NNEArch, cfg: NNETrainCfg):
    """data: the TRAINING plans (validation plans are split off here). Returns model, scalers, history."""
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    S = len(data.X)
    perm = rng.permutation(S)
    n_val = max(2, int(round(cfg.val_fraction * S)))
    val, tr = data.subset(perm[:n_val]), data.subset(perm[n_val:])
    sc = make_scalers(tr, F_pool, x_ub)
    F_t = torch.as_tensor(sc.f(F_pool), dtype=torch.float32)
    model = NNE(data.X.shape[1], F_pool.shape[1], arch)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(5, cfg.patience // 3))
    lossf = nn.MSELoss()
    steps = max(cfg.min_steps_per_epoch, int(np.ceil(len(tr.X) / cfg.batch_size)))
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    hist = {"train": [], "val": []}
    t0 = time.perf_counter()
    lo, hi = np.log(cfg.k_min), np.log(max(cfg.k_min, cfg.k_cap))
    for ep in range(cfg.epochs):
        model.train()
        tl = 0.0
        for _ in range(steps):
            b = rng.choice(len(tr.X), size=min(cfg.batch_size, len(tr.X)), replace=False)
            K = int(round(np.exp(rng.uniform(lo, hi))))
            xs, feat, mask, y, _ = _batch(tr, b, K, F_t, sc, rng)
            opt.zero_grad()
            loss = lossf(model(xs, feat, mask), y)
            loss.backward()
            opt.step()
            tl += loss.item() / steps
        va = eval_loss(model, val, F_t, sc)
        sched.step(va)
        hist["train"].append(tl); hist["val"].append(va)
        if va < best - 1e-9:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if cfg.verbose and ep % 25 == 0:
            print(f"[nne] epoch {ep:4d}  train {tl:.5f}  val {va:.5f}")
        if cfg.patience and bad >= cfg.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    hist.update(train_time=time.perf_counter() - t0, epochs_run=len(hist["train"]), best_val=float(best),
                n_train=len(tr.X), n_val=len(val.X))
    return model, sc, hist


@torch.no_grad()
def eval_loss(model, data: SparseData, F_t, sc, chunk=64) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data.X), chunk):
        b = np.arange(i, min(i + chunk, len(data.X)))
        xs, feat, mask, y, _ = _batch(data, b, None, F_t, sc, None)
        tot += float(((model(xs, feat, mask) - y) ** 2).sum()); n += len(b)
    return tot / max(n, 1)


# ================================================================================================ prediction
@torch.no_grad()
def predict_plan_sets(model, data: SparseData, F_pool, sc: NNEScalers, chunk=64):
    """Predicted mean window cost (EUR) of every plan over ITS OWN full window list, and the true mean."""
    model.eval()
    F_t = torch.as_tensor(sc.f(F_pool), dtype=torch.float32)
    pred, true = [], []
    for i in range(0, len(data.X), chunk):
        b = np.arange(i, min(i + chunk, len(data.X)))
        xs, feat, mask, _, y = _batch(data, b, None, F_t, sc, None)
        pred.append(model(xs, feat, mask).numpy() * sc.y_std + sc.y_mean); true.append(y)
    return np.concatenate(pred), np.concatenate(true)


@torch.no_grad()
def fingerprint(model, F_set: np.ndarray, sc: NNEScalers, chunk: int = 4096) -> np.ndarray:
    """xi_lambda of a window set (any size). Mean of Psi1 is computed in chunks, then Psi2."""
    model.eval()
    Fs = torch.as_tensor(sc.f(F_set), dtype=torch.float32)
    acc = torch.zeros(model.arch.d1)
    for i in range(0, len(Fs), chunk):
        acc += model.psi1(Fs[i:i + chunk]).sum(0)
    return model.psi2((acc / len(Fs))[None])[0].double().numpy()


@torch.no_grad()
def predict_fixed_set(model, X: np.ndarray, lam: np.ndarray, sc: NNEScalers) -> np.ndarray:
    """Predicted mean window cost (EUR) of plans X for one fixed scenario set (fingerprint lam)."""
    model.eval()
    xs = torch.as_tensor(sc.x(np.atleast_2d(X)), dtype=torch.float32)
    L = torch.as_tensor(lam, dtype=torch.float32)[None].repeat(len(xs), 1)
    return model.phi(xs, L).numpy() * sc.y_std + sc.y_mean


def regression_metrics(pred, true, prefix="") -> dict:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    ok = ~(np.isnan(pred) | np.isnan(true))
    p, t = pred[ok], true[ok]
    err = p - t
    ss = ((t - t.mean()) ** 2).sum()
    return {f"{prefix}mae": float(np.abs(err).mean()), f"{prefix}rmse": float(np.sqrt((err ** 2).mean())),
            f"{prefix}rel_mae_pct": float(100 * np.abs(err).mean() / max(np.abs(t).mean(), 1e-9)),
            f"{prefix}mape_pct": float(100 * np.mean(np.abs(err) / np.maximum(np.abs(t), 1.0))),
            f"{prefix}r2": float(1 - (err ** 2).sum() / ss) if ss > 0 else float("nan"),
            f"{prefix}bias_pct": float(100 * err.mean() / max(np.abs(t).mean(), 1e-9)), f"{prefix}n": int(ok.sum())}
