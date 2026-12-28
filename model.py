"""Detection models: MLP baseline, residual GCN, and a DANN head.

Why a *residual* GCN: the CAN co-occurrence graph is almost complete (all IDs
appear in every window), so a plain `A @ H` layer averages each node with the
whole bus and washes out a single-ID anomaly.  The residual form keeps the
node's own signal while adding graph context, which matters for detecting
one-signal spoofing attacks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from can_synth import N_NODES
from features import N_FEAT


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam):
    return GradReverse.apply(x, lam)


def masked_pool(H, presence):
    """Mean / max / min over present nodes only (presence: [B,N,1] bool)."""
    p = presence.float()
    cnt = p.sum(1).clamp_min(1.0)
    mean = (H * p).sum(1) / cnt
    mx = H.masked_fill(~presence, -1e9).max(1).values
    mn = H.masked_fill(~presence, 1e9).min(1).values
    return torch.cat([mean, mx, mn], dim=-1)


class MLP(nn.Module):
    """No graph: masked mean/max/min pool of node features, then an MLP."""

    def __init__(self, n_feat=N_FEAT, hidden=64, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * n_feat, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def encode(self, X, A=None):
        return masked_pool(X, X[..., 0:1] > 0.5)

    def forward(self, X, A=None):
        g = self.encode(X, A)
        return self.net(g), g


class GCN(nn.Module):
    """Two residual GCN layers over the per-window CAN-ID co-occurrence graph."""

    def __init__(self, n_feat=N_FEAT, hidden=64, n_classes=2,
                 id_embed_dim=0, n_ids=N_NODES, n_domains=0):
        super().__init__()
        self.id_embed = (
            nn.Embedding(n_ids, id_embed_dim) if id_embed_dim > 0 else None
        )
        in_feat = n_feat + id_embed_dim
        self.w1 = nn.Linear(in_feat, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.cls = nn.Linear(3 * hidden, n_classes)
        self.dom = nn.Linear(3 * hidden, n_domains) if n_domains > 0 else None

    def encode(self, X, A):
        presence = X[..., 0:1] > 0.5
        B = X.shape[0]
        if self.id_embed is not None:
            e = self.id_embed.weight.unsqueeze(0).expand(B, -1, -1)
            X = torch.cat([X, e], dim=-1)
        Z = self.w1(X)
        H = F.relu(Z + torch.bmm(A, Z))
        Z2 = self.w2(H)
        H = F.relu(Z2 + torch.bmm(A, Z2))
        return masked_pool(H, presence)

    def forward(self, X, A):
        g = self.encode(X, A)
        return self.cls(g), g


def build_model(kind, n_classes=2, n_domains=0, n_ids=N_NODES):
    """`n_ids` must be the number of graph nodes (known IDs + other)."""
    if kind == "mlp":
        return MLP(n_classes=n_classes)
    if kind == "gcn":
        return GCN(n_classes=n_classes, n_domains=n_domains, n_ids=n_ids)
    if kind == "gcn_id":
        return GCN(
            n_classes=n_classes, id_embed_dim=8,
            n_domains=n_domains, n_ids=n_ids,
        )
    raise ValueError(kind)


def param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
