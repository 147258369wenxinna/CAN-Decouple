"""Residual GAT capacity control for the TVT strong-baseline check.

The paper's detector is a residual GCN whose aggregation operator is a fixed,
row-normalised top-k adjacency.  A reviewer's first question is whether the
reported ordering is an artifact of that particular operator.  This module
replaces *only* the aggregation with multi-head attention while keeping the
residual form, the pooling, the classifier, and the parameter count within
3.5% of the GCN:

    GCN:  H = relu(Z + A Z),            Z = W X
    GAT:  H = relu(Z + Attn(Z, A)),     Z = W X

Attention is applied to the already-projected Z (not to a second projection),
so the only extra parameters are the two scoring vectors per layer.  With
4 heads x 16 dims the concatenated attention output is 64, matching the
hidden width, and the residual add is shape-compatible exactly as in the GCN.

Edges are those with A > 0 (top-k plus self-loop).  Absent nodes are masked
at pooling, as in the GCN; propagation itself is not presence-masked, again
matching the GCN, so the comparison isolates the aggregation operator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from can_synth import N_NODES
from features import N_FEAT
from model import masked_pool


class MultiHeadAttentionAgg(nn.Module):
    """One attention-weighted neighbourhood aggregation over a fixed graph."""

    def __init__(self, dim=64, heads=4, negative_slope=0.2):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.dim, self.heads = dim, heads
        self.out_per_head = dim // heads
        self.att_src = nn.Parameter(torch.empty(heads, self.out_per_head))
        self.att_dst = nn.Parameter(torch.empty(heads, self.out_per_head))
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, Z, A):
        # Sparse formulation: A has only top-k + self-loop entries, so the
        # dense B x N x N score tensor is mostly masked.  Gather the edges,
        # softmax within each (batch, destination) segment, then scatter-add.
        # This is mathematically identical to the dense masked softmax.
        B, N, _ = Z.shape
        h, d = self.heads, self.out_per_head
        Zh = Z.view(B, N, h, d)
        a_s = (Zh * self.att_src).sum(-1)          # [B,N,H]
        a_d = (Zh * self.att_dst).sum(-1)          # [B,N,H]

        b, i, j = (A > 0).nonzero(as_tuple=False).unbind(1)
        e = F.leaky_relu(a_s[b, i] + a_d[b, j], self.negative_slope)  # [E,H]
        seg = b * N + i

        emax = torch.full((B * N, h), float("-inf"), device=Z.device,
                          dtype=Z.dtype)
        emax.scatter_reduce_(0, seg.unsqueeze(1).expand(-1, h), e,
                             reduce="amax", include_self=True)
        ex = torch.exp(e - emax[seg])
        den = torch.zeros((B * N, h), device=Z.device, dtype=Z.dtype)
        den.index_add_(0, seg, ex)
        alpha = ex / den[seg].clamp_min(1e-12)

        contrib = (alpha.unsqueeze(-1) * Zh[b, j]).reshape(len(b), h * d)
        out = torch.zeros((B * N, h * d), device=Z.device, dtype=Z.dtype)
        out.index_add_(0, seg, contrib)
        return out.view(B, N, self.dim)


class ResidualGAT(nn.Module):
    """Two residual attention layers; otherwise identical to model.GCN."""

    def __init__(self, n_feat=N_FEAT, hidden=64, n_classes=2,
                 n_ids=N_NODES, n_domains=0, heads=4):
        super().__init__()
        self.w1 = nn.Linear(n_feat, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.att1 = MultiHeadAttentionAgg(hidden, heads)
        self.att2 = MultiHeadAttentionAgg(hidden, heads)
        self.cls = nn.Linear(3 * hidden, n_classes)
        self.dom = nn.Linear(3 * hidden, n_domains) if n_domains > 0 else None

    def encode(self, X, A):
        presence = X[..., 0:1] > 0.5
        Z = self.w1(X)
        H = F.relu(Z + self.att1(Z, A))
        Z2 = self.w2(H)
        H = F.relu(Z2 + self.att2(Z2, A))
        return masked_pool(H, presence)

    def forward(self, X, A):
        g = self.encode(X, A)
        return self.cls(g), g
