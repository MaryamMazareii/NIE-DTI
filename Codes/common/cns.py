"""Module 2 - Cross-Neighbourhood Selection, repaired and extended.

DCGAT-DTI's second headline contribution is a GCN + Gumbel-Softmax network
that "dynamically selects cross-modal neighbours".  In the released code
(module/cognn_cross.py, Cross_GAT.forward) the mask it produces is computed
and then immediately discarded:

    mask = torch.outer(m1, m2)
    mask = torch.ones_like(mask)      # <- selection disabled

Every cross-modal edge is therefore kept, and the CNS network contributes
nothing but wasted compute.  This module provides:

  * `SoftCNS`  - the paper's mechanism as described: per-node Gumbel-Softmax
                 keep/drop, outer-product cross mask.  Restores their intent.
  * `TopKCNS`  - selection by *hard top-k* cross neighbours per node using a
                 straight-through relaxation, so each node attends to a fixed
                 budget of the most relevant counterparts instead of an
                 unconstrained subset.  Sparser, better conditioned, and it
                 makes the selection budget an explicit hyperparameter.

Both return a (n_drug, n_prot) mask in [0, 1] that multiplies the cross-modal
attention logits.  `mode="off"` reproduces the released all-ones behaviour so
the ablation is a one-flag change.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitGCN(nn.Module):
    """GCN that scores each node for cross-modal relevance.

    Same shape as DCGAT's LogitGCN (residual GCN stack -> 2 logits per node),
    kept compatible so their pretrained configs still apply.
    """

    def __init__(self, in_channels, hidden_channels, out_channels=2,
                 num_layers=4, dropout=0.5):
        super().__init__()
        from torch_geometric.nn import GCNConv
        from torch_geometric.nn import BatchNorm

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.norm1 = BatchNorm(hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(max(num_layers - 2, 0)):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.norms.append(BatchNorm(hidden_channels))
        self.conv_out = GCNConv(hidden_channels, out_channels)
        self.norm_out = BatchNorm(out_channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.dropout(self.act(self.norm1(self.conv1(x, edge_index))))
        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = self.dropout(self.act(norm(conv(x, edge_index))))
            x = x + residual
        return self.norm_out(self.conv_out(x, edge_index))


class CrossNeighbourhoodSelection(nn.Module):
    """Learned sparse selection of cross-modal neighbours.

    mode:
      "off"  - all-ones mask (reproduces the released DCGAT behaviour)
      "soft" - per-node Gumbel-Softmax gate, outer product (paper as written)
      "topk" - per-node hard top-k over cross-modal affinity, straight-through
    """

    def __init__(self, drug_dim: int, prot_dim: int, hidden: int = 256,
                 mode: str = "topk", tau: float = 0.5, top_k: int = 16,
                 num_layers: int = 4):
        super().__init__()
        assert mode in {"off", "soft", "topk"}
        self.mode = mode
        self.tau = tau
        self.top_k = top_k

        if mode == "soft":
            self.gcn_drug = LogitGCN(drug_dim, hidden, 2, num_layers)
            self.gcn_prot = LogitGCN(prot_dim, hidden, 2, num_layers)
        elif mode == "topk":
            # project both modalities into a shared space so cross-modal
            # affinity is well defined (DCGAT never did this - its drug and
            # protein embeddings live in 768-d and 1280-d respectively)
            self.gcn_drug = LogitGCN(drug_dim, hidden, hidden, num_layers)
            self.gcn_prot = LogitGCN(prot_dim, hidden, hidden, num_layers)
            self.scale = hidden ** -0.5

    def forward(self, x_drug, edge_drug, x_prot, edge_prot):
        n_d, n_p = x_drug.size(0), x_prot.size(0)

        if self.mode == "off":
            return x_drug.new_ones(n_d, n_p)

        if self.mode == "soft":
            logit_d = self.gcn_drug(x_drug, edge_drug)
            logit_p = self.gcn_prot(x_prot, edge_prot)
            # hard=True keeps the forward pass discrete while the straight-
            # through estimator carries gradients back to the GCNs
            m_d = F.gumbel_softmax(logit_d, tau=self.tau, hard=True)[:, 0]
            m_p = F.gumbel_softmax(logit_p, tau=self.tau, hard=True)[:, 0]
            return torch.outer(m_d, m_p)

        # ---- topk ----
        z_d = self.gcn_drug(x_drug, edge_drug)
        z_p = self.gcn_prot(x_prot, edge_prot)
        affinity = (z_d @ z_p.t()) * self.scale            # (n_d, n_p)

        if self.training:
            # Gumbel noise makes the selection stochastic during training,
            # which is what lets the scorer explore alternative neighbours.
            # Parenthesise carefully: `-torch.log(u).clamp_min(eps)` would
            # clamp the *negative* log to +eps and then negate it, so the
            # outer log would see a negative number and return NaN.
            u = torch.rand_like(affinity).clamp_min(1e-10)
            noise = -torch.log((-torch.log(u)).clamp_min(1e-10))
            affinity = affinity + self.tau * noise

        k = min(self.top_k, n_p)
        idx = affinity.topk(k, dim=1).indices
        hard = torch.zeros_like(affinity).scatter_(1, idx, 1.0)

        # straight-through: hard mask forward, soft gradient backward
        soft = torch.softmax(affinity, dim=1)
        return hard + soft - soft.detach()

    def sparsity(self, mask: torch.Tensor) -> torch.Tensor:
        """Fraction of cross-modal edges kept - logged for the ablation."""
        return (mask > 0).float().mean()
