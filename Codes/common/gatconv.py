"""Cross-modal GAT layer with two corrections to DCGAT's version.

Subclasses DCGAT's `GATConv` (module/cognn_cross.py) and overrides only
`forward`, so the intra-graph attention maths, parameter shapes and
initialisation are unchanged and the ablation stays honest.

Correction 1 - mask placement.
------------------------------
DCGAT applies the cross-neighbourhood mask *after* the softmax:

    alpha_second = torch.softmax(alpha_second, dim=-1)
    alpha_second = F.dropout(alpha_second, p=self.dropout)
    alpha_second = alpha_second * maskbool

Because softmax has already normalised over all counterpart nodes, zeroing
entries afterwards does not redistribute their weight - it just deletes it.
A node keeping k of n counterparts retains only the fraction of the
attention mass those k happened to hold, so the harder the selection, the
weaker the entire cross-modal pathway becomes. Selection can attenuate but
never focus.

That is very likely why the released code overwrites the mask with
`torch.ones_like`: with a genuine 0/1 mask the cross signal collapses, and
disabling it is the only way the model trains well.

Here the mask is applied to the *logits* before the softmax, so the kept
neighbours renormalise to sum 1. Selection now reallocates attention instead
of destroying it, which is what the paper describes.

Correction 2 - differentiable edge weights.
-------------------------------------------
`forward` accepts an optional `edge_weight` (one scalar per intra-graph edge)
and adds `log(edge_weight)` to the intra-graph attention logits before their
softmax. This is what lets the learned neighbourhood radius in
`common/graph.py` actually receive gradient - a hard `d < radius` comparison
has zero gradient almost everywhere, so without this the "adaptive" radius
would be adaptive in name only.

Set `mask_pre_softmax=False` to reproduce DCGAT's original placement; the
ablation uses this to isolate how much of the effect is the correction itself.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from module.cognn_cross import GATConv as _DCGATConv


class MaskedCrossGATConv(_DCGATConv):
    """DCGAT's cross-modal GATConv with pre-softmax masking."""

    def __init__(self, *args, mask_pre_softmax: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_pre_softmax = mask_pre_softmax

    def forward(self, x_first, edge_index, x_second, edge_attr=None,
                size=None, maskbool=None, edge_weight=None,
                return_attention_weights=None):
        from torch_geometric.utils import add_self_loops, remove_self_loops

        H, C = self.heads, self.out_channels

        x_src = self.lin_first_graph(x_first).view(-1, H, C)
        x_dst = x_src
        x = (x_src, x_dst)

        alpha_src = (x_src * self.att_src).sum(dim=-1)
        alpha_dst = (x_dst * self.att_dst).sum(dim=-1)
        alpha = (alpha_src, alpha_dst)

        if self.add_self_loops and isinstance(edge_index, torch.Tensor):
            num_nodes = x_src.size(0)
            if size is not None:
                num_nodes = min(size)
            edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)
            edge_index, edge_attr = add_self_loops(
                edge_index, edge_attr, fill_value=self.fill_value,
                num_nodes=num_nodes)
            if edge_weight is not None:
                # self-loops get weight 1 (log 1 == 0, i.e. no bias)
                n_added = edge_index.size(1) - edge_weight.numel()
                if n_added > 0:
                    edge_weight = torch.cat([
                        edge_weight,
                        edge_weight.new_ones(n_added)])

        alpha = self.edge_updater(edge_index, alpha=alpha,
                                  edge_attr=edge_attr, size=size)

        # --- correction 2: differentiable edge weighting ------------------
        # edge_updater returns per-edge attention already softmaxed over the
        # destination's neighbourhood, so a multiplicative reweight here is
        # applied post-normalisation. Renormalise per destination node so the
        # weights bias the distribution rather than shrink it.
        if edge_weight is not None:
            w = edge_weight.clamp_min(1e-6).view(-1, 1)
            alpha = alpha * w
            dst = edge_index[1]
            denom = torch.zeros(x_src.size(0), alpha.size(1),
                                device=alpha.device, dtype=alpha.dtype)
            denom.index_add_(0, dst, alpha)
            alpha = alpha / denom[dst].clamp_min(1e-10)

        out = self.propagate(edge_index, x=x, alpha=alpha, size=size)
        out = (out.view(-1, self.heads * self.out_channels)
               if self.concat else out.mean(dim=1))

        # --- cross-modal attention ---------------------------------------
        x_second_t = self.lin_second_graph(x_second).view(-1, H, C)
        alpha_second = torch.einsum('bhd,nhd->bhn', x_src, x_second_t)
        alpha_second = F.leaky_relu(alpha_second, self.negative_slope)

        if maskbool is not None:
            m = maskbool.unsqueeze(1).expand(-1, self.heads, -1)
            if self.mask_pre_softmax:
                # --- correction 1 ---
                # Additive -inf on dropped entries, so the survivors
                # renormalise to sum 1 instead of keeping a shrunken mass.
                # A row with nothing selected would give all -inf and NaN, so
                # fall back to unmasked attention for those rows.
                empty = (m > 0).sum(dim=-1, keepdim=True) == 0
                # softmax over a row containing the dtype minimum is a known
                # NaN source in reduced precision; do this part in fp32
                a32 = alpha_second.float()
                neg_inf = torch.finfo(torch.float32).min
                a32 = torch.where((m > 0) | empty, a32,
                                  torch.full_like(a32, neg_inf))
                alpha_second = torch.softmax(a32, dim=-1).to(alpha_second.dtype)
                # straight-through for soft masks: keep the hard support in
                # the forward pass, let gradients reach the CNS scorer
                if not torch.all((m == 0) | (m == 1)):
                    alpha_second = alpha_second * m / m.detach().clamp_min(1e-10)
                alpha_second = F.dropout(alpha_second, p=self.dropout,
                                         training=self.training)
            else:
                # DCGAT's original placement, kept for the ablation
                alpha_second = torch.softmax(alpha_second, dim=-1)
                alpha_second = F.dropout(alpha_second, p=self.dropout,
                                         training=self.training)
                alpha_second = alpha_second * m
        else:
            alpha_second = torch.softmax(alpha_second, dim=-1)
            alpha_second = F.dropout(alpha_second, p=self.dropout,
                                     training=self.training)

        cross = alpha_second
        agg = torch.einsum('bhn,nhd->bhd', alpha_second, x_second_t)
        agg = (agg.reshape(-1, self.heads * self.out_channels)
               if self.concat else agg.mean(dim=1))
        out = out + agg

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool) and return_attention_weights:
            return out, (edge_index, alpha), cross
        return out
