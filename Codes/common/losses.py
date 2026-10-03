"""Module 3 - Hard-negative supervised contrastive loss.

Two objectives live here.

`dcgat_contrastive` reproduces the released DCGAT loss exactly, as the
ablation floor.  Note it is not a standard InfoNCE: the positive term sums
exp(logits) over the masked entries and takes -log of that sum, so the
"positive" and "negative" terms do not share a denominator.  Reproduced
verbatim rather than silently corrected, because the ablation has to compare
against what they actually ran.

`HardNegativeNTXent` is the contribution.  Prior contrastive DTI work -
CCL-DTI (BMC Bioinformatics 2024) evaluates max-margin, triplet, N-pair and
NT-Xent, and DCGAT uses a supervised InfoNCE variant - weights every negative
equally.  Under a cold-start split the model must discriminate against
entities it has never seen, and the negatives that matter are the ones that
look like positives.  Uniform weighting spends most of the loss on trivially
separable pairs.

Following the hardness-reweighting idea of Robinson et al. (ICLR 2021), each
negative is reweighted by exp(beta * sim) so that near-miss pairs dominate the
denominator.  `beta=0` recovers standard supervised NT-Xent, which makes the
ablation a single scalar.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.autocast(device_type="cuda", enabled=False)
def dcgat_contrastive(z1, z2, maskbool, temperature: float = 0.5):
    """DCGAT-DTI's released contrastive loss (module/cognn_cross.py:49).

    Kept bit-for-bit as the ablation baseline. z1/z2 are node embeddings for
    the two modalities; maskbool marks interacting pairs.

    Computed in fp32 even under bf16 autocast: the loss exponentiates logits
    and takes logs of sums, which is exactly where reduced precision produces
    inf/NaN. The cost is negligible - these are (n_drug x n_prot) matrices,
    not the bulk of the network.
    """
    z1, z2 = z1.float(), z2.float()
    maskbool = maskbool.float()
    z1 = F.normalize(z1, p=2, dim=-1)
    z2 = F.normalize(z2, p=2, dim=-1)
    logits = torch.matmul(z1, z2.T) / temperature
    exp_logits = torch.exp(logits) * maskbool
    positive_loss = -torch.log(exp_logits.sum(dim=-1) + 1e-10)
    negative_loss = torch.log(torch.exp(logits).sum(dim=-1) + 1e-10)
    return (positive_loss + negative_loss).mean()


class HardNegativeNTXent(nn.Module):
    """Supervised NT-Xent with hardness-reweighted negatives.

    For anchor i with positive set P(i) and negative set N(i):

        L_i = -1/|P(i)| * sum_{p in P(i)} log
                  exp(s_ip / t) / ( exp(s_ip / t) + sum_{n in N(i)} w_in * exp(s_in / t) )

        w_in = exp(beta * s_in) / mean_n exp(beta * s_in)

    The weights are normalised to mean 1 so that beta changes *where* the loss
    puts its mass, not the overall gradient scale - otherwise beta would be
    confounded with the loss weight lambda_ct.

    Anchors with no positive in the batch contribute nothing (masked out
    rather than dropped, to keep the reduction shape-stable).

    Args:
        temperature: NT-Xent temperature.
        beta:        hardness concentration. 0 -> uniform negatives
                     (standard supervised NT-Xent). 0.5-2.0 is the useful
                     range; higher focuses harder.
        symmetric:   average the loss over both directions (drug->prot and
                     prot->drug). DCGAT computes both separately and adds
                     them; doing it here keeps the two consistent.
    """

    def __init__(self, temperature: float = 0.5, beta: float = 1.0,
                 symmetric: bool = True):
        super().__init__()
        self.temperature = temperature
        self.beta = beta
        self.symmetric = symmetric

    @torch.autocast(device_type="cuda", enabled=False)
    def _directional(self, z_a, z_b, pos_mask):
        # z_a: (Na, D), z_b: (Nb, D), pos_mask: (Na, Nb) in {0,1}
        # fp32 for the same reason as dcgat_contrastive: exp/log of similarity
        # logits is where bf16 loses it.
        z_a, z_b, pos_mask = z_a.float(), z_b.float(), pos_mask.float()
        z_a = F.normalize(z_a, p=2, dim=-1)
        z_b = F.normalize(z_b, p=2, dim=-1)
        sim = z_a @ z_b.t()                                   # (Na, Nb)
        logits = sim / self.temperature

        # numerical stability: subtract per-row max before exponentiating
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(logits)

        neg_mask = 1.0 - pos_mask

        if self.beta > 0:
            # hardness weights over negatives only, normalised to mean 1
            w = torch.exp(self.beta * sim.detach()) * neg_mask
            denom = w.sum(dim=1, keepdim=True).clamp_min(1e-10)
            n_neg = neg_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            w = w / denom * n_neg
        else:
            w = neg_mask

        neg_term = (exp_logits * w * neg_mask).sum(dim=1, keepdim=True)

        # log prob of each positive against (itself + reweighted negatives)
        log_prob = logits - torch.log(exp_logits + neg_term + 1e-10)

        n_pos = pos_mask.sum(dim=1)
        valid = n_pos > 0
        if not valid.any():
            return z_a.new_zeros(())

        per_anchor = -(pos_mask * log_prob).sum(dim=1)[valid] / n_pos[valid]
        return per_anchor.mean()

    def forward(self, z_drug, z_prot, pos_mask):
        """pos_mask: (n_drug, n_prot), 1 where the pair interacts."""
        loss = self._directional(z_drug, z_prot, pos_mask)
        if self.symmetric:
            loss = 0.5 * (loss + self._directional(z_prot, z_drug,
                                                   pos_mask.t()))
        return loss


def build_pair_mask(inv_drug, inv_target, y, n_drug, n_prot):
    """Vectorised replacement for DCGAT's `update_maskbool`.

    The released version loops over the batch in Python
    (module/cognn_cross.py:61) and runs once per batch per direction, which
    dominates wall-clock time on the larger datasets.  This is the same
    computation as a single scatter.

    Returns (n_drug, n_prot) float mask, 1 where a labelled positive pair
    exists in this batch.
    """
    mask = torch.zeros(n_drug, n_prot, device=y.device, dtype=torch.float)
    pos = y > 0.5
    if pos.any():
        mask[inv_drug[pos], inv_target[pos]] = 1.0
    return mask
