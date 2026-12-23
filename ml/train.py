"""Training loop with switchable learning method + prediction helpers."""
from __future__ import annotations
import copy, time
import numpy as np
import torch
import torch.nn as nn

from config import NNConfig
from ml.dataset import SplitData, Scalers
from ml.network import SurrogateNet


def _make_optimizer(params, c: NNConfig):
    name = c.optimizer.lower()
    if name == "adam":    return torch.optim.Adam(params, lr=c.lr, weight_decay=c.weight_decay)
    if name == "adamw":   return torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay)
    if name == "sgd":     return torch.optim.SGD(params, lr=c.lr, momentum=c.momentum, weight_decay=c.weight_decay)
    if name == "rmsprop": return torch.optim.RMSprop(params, lr=c.lr, momentum=c.momentum, weight_decay=c.weight_decay)
    if name == "lbfgs":   return torch.optim.LBFGS(params, lr=c.lr if c.lr > 0.01 else 1.0, max_iter=20, history_size=20,
                                                   line_search_fn="strong_wolfe")
    raise ValueError(f"unknown optimizer '{c.optimizer}'")


def _make_scheduler(opt, c: NNConfig):
    name = c.scheduler.lower()
    if name == "none":    return None
    if name == "step":    return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, c.epochs // 4), gamma=0.5)
    if name == "cosine":  return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c.epochs)
    if name == "plateau": return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(5, c.early_stopping_patience // 3))
    raise ValueError(f"unknown scheduler '{c.scheduler}'")


def _make_loss(c: NNConfig):
    return {"mse": nn.MSELoss(), "mae": nn.L1Loss(), "huber": nn.HuberLoss(delta=1.0)}[c.loss.lower()]


def train_network(data: SplitData, cfg: NNConfig, verbose: bool = True):
    torch.manual_seed(cfg.seed)
    n_in = data.Xs.shape[1] + data.XIs.shape[1]
    model = SurrogateNet(n_in, cfg)
    opt, sched, loss_fn = _make_optimizer(model.parameters(), cfg), None, _make_loss(cfg)
    sched = _make_scheduler(opt, cfg)
    X_tr, y_tr = data.batch("train")
    has_val = data.size("val") > 0
    X_va, y_va = data.batch("val") if has_val else (None, None)
    n = len(y_tr)
    hist = {"train": [], "val": [], "lr": []}
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()
    for ep in range(cfg.epochs):
        model.train()
        if cfg.optimizer.lower() == "lbfgs":                     # full-batch method
            def closure():
                opt.zero_grad(); l = loss_fn(model(X_tr), y_tr); l.backward(); return l
            opt.step(closure)
        else:
            perm = rng.permutation(n)
            for b in range(0, n, cfg.batch_size):
                sel = perm[b:b + cfg.batch_size]
                opt.zero_grad()
                loss_fn(model(X_tr[sel]), y_tr[sel]).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            tr = loss_fn(model(X_tr), y_tr).item()
            va = loss_fn(model(X_va), y_va).item() if has_val else tr
        hist["train"].append(tr); hist["val"].append(va); hist["lr"].append(opt.param_groups[0]["lr"])
        if sched is not None:
            sched.step(va) if cfg.scheduler.lower() == "plateau" else sched.step()
        if va < best - 1e-9:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose and (ep % 25 == 0 or ep == cfg.epochs - 1):
            print(f"[nn] epoch {ep:4d}  train {tr:.5f}  val {va:.5f}")
        if cfg.early_stopping_patience and bad >= cfg.early_stopping_patience:
            if verbose: print(f"[nn] early stop at epoch {ep}")
            break
    model.load_state_dict(best_state)
    model.eval()
    hist["train_time"] = time.perf_counter() - t0
    return model, hist


@torch.no_grad()
def predict_table(model: SurrogateNet, scalers: Scalers, X: np.ndarray, XI: np.ndarray) -> np.ndarray:
    """Predicted Q[s, n] (original units) for all plans in X and all scenarios (feature rows) in XI."""
    model.eval()
    Xs = torch.as_tensor(scalers.x(X), dtype=torch.float32)
    XIs = torch.as_tensor(scalers.xi(XI), dtype=torch.float32)
    S, N = len(X), len(XI)
    out = np.zeros((S, N))
    for n in range(N):
        inp = torch.cat([Xs, XIs[n].expand(S, -1)], dim=1)
        out[:, n] = scalers.y_inv(model(inp).numpy().astype(float))
    return out
