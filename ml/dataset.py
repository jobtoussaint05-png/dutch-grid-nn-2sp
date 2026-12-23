"""
Turns the second-stage table into NN training rows and handles scaling and splitting.

One row = (investment plan x_s, scenario xi_n) -> Q[s, n].  To save memory rows are not materialised:
we store x [S,n_x], xi [N,n_f] and index pairs, and concatenate per mini-batch.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

from config import NNConfig


@dataclass
class Scalers:
    x_scale: np.ndarray      # x / x_scale  (x_scale = sampling upper bounds -> inputs in [0,1])
    xi_mean: np.ndarray
    xi_std: np.ndarray
    y_mean: float
    y_std: float
    y_transform: str

    def x(self, X):  return X / self.x_scale
    def xi(self, XI): return (XI - self.xi_mean) / self.xi_std
    def y_fwd(self, Q):
        q = np.log1p(Q) if self.y_transform == "log1p" else Q
        return (q - self.y_mean) / self.y_std
    def y_inv(self, y):
        q = y * self.y_std + self.y_mean
        return np.expm1(q) if self.y_transform == "log1p" else q


@dataclass
class SplitData:
    scalers: Scalers
    Xs: torch.Tensor          # [S, n_x] scaled
    XIs: torch.Tensor         # [N, n_f] scaled
    Q: np.ndarray             # [S, N] original units
    idx: dict                 # "train","val","test" -> (s_idx, n_idx) arrays
    plans: dict               # "train","val","test" -> plan indices (split_by == "x") or None

    def batch(self, split: str, sel=None):
        s, n = self.idx[split]
        if sel is not None:
            s, n = s[sel], n[sel]
        inp = torch.cat([self.Xs[s], self.XIs[n]], dim=1)
        y = torch.as_tensor(self.scalers.y_fwd(self.Q[s, n]), dtype=torch.float32)
        return inp, y

    def size(self, split): return len(self.idx[split][0])


def make_split(X: np.ndarray, Q: np.ndarray, XI: np.ndarray, x_ub: np.ndarray, cfg: NNConfig) -> SplitData:
    S, N = Q.shape
    rng = np.random.default_rng(cfg.seed)
    valid = ~np.isnan(Q)
    if cfg.split_by == "x":
        perm = rng.permutation(S)
        n_test = max(1, int(round(cfg.test_fraction * S)))
        n_val = max(1, int(round(cfg.val_fraction * (S - n_test)))) if cfg.val_fraction > 0 else 0
        plans = {"test": perm[:n_test], "val": perm[n_test:n_test + n_val], "train": perm[n_test + n_val:]}
        idx = {}
        for k, ps in plans.items():
            ss, nn_ = np.meshgrid(ps, np.arange(N), indexing="ij")
            ss, nn_ = ss.ravel(), nn_.ravel()
            ok = valid[ss, nn_]
            idx[k] = (ss[ok], nn_[ok])
    elif cfg.split_by == "row":
        ss, nn_ = np.nonzero(valid)
        perm = rng.permutation(len(ss))
        n_test = int(round(cfg.test_fraction * len(ss)))
        n_val = int(round(cfg.val_fraction * (len(ss) - n_test)))
        parts = {"test": perm[:n_test], "val": perm[n_test:n_test + n_val], "train": perm[n_test + n_val:]}
        idx = {k: (ss[p], nn_[p]) for k, p in parts.items()}
        plans = {k: None for k in parts}
    else:
        raise ValueError("split_by must be 'x' or 'row'")

    s_tr, n_tr = idx["train"]
    xi_mean = XI.mean(axis=0)
    xi_std = XI.std(axis=0)
    xi_std = np.where(xi_std < 1e-8, 1.0, xi_std)           # constant features (e.g. all-zero night radiation)
    q_tr = Q[s_tr, n_tr]
    q_tr = np.log1p(q_tr) if cfg.target_transform == "log1p" else q_tr
    sc = Scalers(x_scale=np.maximum(x_ub, 1.0), xi_mean=xi_mean, xi_std=xi_std,
                 y_mean=float(q_tr.mean()), y_std=float(q_tr.std() + 1e-12), y_transform=cfg.target_transform)
    return SplitData(sc, torch.as_tensor(sc.x(X), dtype=torch.float32),
                     torch.as_tensor(sc.xi(XI), dtype=torch.float32), Q, idx, plans)
