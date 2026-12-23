"""Per-scenario surrogate  Q_hat(x, xi) : feed-forward network (plain linear layers + activation)."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from config import NNConfig

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU, "silu": nn.SiLU}


class SurrogateNet(nn.Module):
    def __init__(self, in_dim: int, cfg: NNConfig):
        super().__init__()
        if cfg.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}")
        layers, d = [], in_dim
        for _ in range(cfg.hidden_layers):
            layers += [nn.Linear(d, cfg.nodes_per_layer), ACTIVATIONS[cfg.activation]()]
            d = cfg.nodes_per_layer
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.activation = cfg.activation

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def export_weights(self):
        """List of (W [out,in], b [out]) numpy arrays - used to build the MILP embedding without extra libraries."""
        return [(m.weight.detach().cpu().double().numpy(), m.bias.detach().cpu().double().numpy())
                for m in self.net if isinstance(m, nn.Linear)]
