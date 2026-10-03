"""Module 7 - neighbour interaction profiles, and cold-start simulation.

WHAT THE MODEL WAS MISSING.

Under a cold-start split the test entity has no interaction history, so every
usable signal has to come from entities that resemble it. The GAT already
passes those neighbours' *features*. What it never sees is what those
neighbours actually bind: the interaction matrix enters training only through
the weights, never as evidence at prediction time.

For a pair (d, t) with neighbour sets N(d) and N(t) drawn from the training
pool, this module supplies two scalars:

    s_drug(d, t) = sum_{d' in N(d)} w(d, d') * Y_train[d', t] / sum w
    s_prot(d, t) = sum_{t' in N(t)} w(t, t') * Y_train[d,  t'] / sum w

"How often do compounds like this one hit this target" and "how often does
this compound hit targets like this one". They are concatenated to the MLP
input, costing two dimensions and one gather per batch.

Similarity-weighted neighbour profiles are classical in DTI - KronRLS and
WNN-GIP are built on them. What is new here is not the feature but what it is
computed over: the same profile over ChemBERTa neighbours and over
fingerprint neighbours are different features, because (see
common/fingerprints.py) the two metrics disagree about who the neighbours are.
The `no_ecfp` x `no_profiles` cell of the ablation is what measures that
interaction, and it is the claim the paper can make that the classical work
cannot.

NO LEAKAGE, BY CONSTRUCTION.
  * Y_train holds training-split positives only; test and validation labels
    never enter it.
  * neighbours come from GlobalKNNGraph, whose pool is already restricted to
    training entities.
  * the pair being scored is never its own evidence: s_drug reads row d' for
    d' != d only, s_prot reads column t' for t' != t only, because an entity
    is never its own neighbour.

COLD-START SIMULATION.

A model handed a strong neighbourhood feature will lean on it, then fall over
when a test entity's neighbourhood is thin. `keep` masks a random subset of
training entities out of the pool for an epoch, so during training the model
repeatedly meets the condition it faces at test time. Standard in cold-start
recommendation; not, as far as we know, used in DTI. It costs nothing - it is
a multiply by a 0/1 vector - and adds no parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NeighbourProfiles(nn.Module):
    """Similarity-weighted neighbour interaction profiles. No parameters."""

    def __init__(self, Y_train: torch.Tensor,
                 drug_nbr: torch.Tensor, drug_w: torch.Tensor,
                 prot_nbr: torch.Tensor, prot_w: torch.Tensor):
        super().__init__()
        # buffers, so .to(device) and checkpointing handle them like the rest
        # of the model; persistent=False keeps them out of the state dict since
        # they are rebuilt per fold from the split
        self.register_buffer("Y", Y_train, persistent=False)
        self.register_buffer("drug_nbr", drug_nbr, persistent=False)
        self.register_buffer("drug_w", drug_w, persistent=False)
        self.register_buffer("prot_nbr", prot_nbr, persistent=False)
        self.register_buffer("prot_w", prot_w, persistent=False)

    @property
    def out_dim(self) -> int:
        return 2

    def forward(self, drugs: torch.Tensor, targets: torch.Tensor,
                keep_drug: torch.Tensor = None,
                keep_prot: torch.Tensor = None) -> torch.Tensor:
        """(B,) global ids in, (B, 2) profile features out."""
        dn = self.drug_nbr[drugs]                       # (B, k)
        dw = self.drug_w[drugs]
        if keep_drug is not None:
            dw = dw * keep_drug[dn]
        # Y[dn, targets] - neighbours of the drug, evaluated at this target
        s_drug = ((dw * self.Y[dn, targets.unsqueeze(1)]).sum(1)
                  / dw.sum(1).clamp_min(1e-8))

        pn = self.prot_nbr[targets]
        pw = self.prot_w[targets]
        if keep_prot is not None:
            pw = pw * keep_prot[pn]
        s_prot = ((pw * self.Y[drugs.unsqueeze(1), pn]).sum(1)
                  / pw.sum(1).clamp_min(1e-8))

        return torch.stack([s_drug, s_prot], dim=1)


def build_train_matrix(train_df, n_drug: int, n_prot: int,
                       device="cpu") -> torch.Tensor:
    """Dense (n_drug, n_prot) matrix of TRAINING positives only.

    Dense is safe at every size in this project - the largest is BindingDB at
    9386 x 903, about 34 MB in fp32 - and it makes the per-batch gather a
    single indexed read instead of a sparse lookup.
    """
    Y = torch.zeros(n_drug, n_prot, device=device)
    d = torch.as_tensor(train_df.iloc[:, 0].to_numpy(), dtype=torch.long)
    t = torch.as_tensor(train_df.iloc[:, 1].to_numpy(), dtype=torch.long)
    y = torch.as_tensor(train_df.iloc[:, 2].to_numpy(), dtype=torch.float)
    pos = y > 0
    Y[d[pos].to(device), t[pos].to(device)] = 1.0
    return Y


def sample_keep(n: int, dropout: float, device, generator=None) -> torch.Tensor:
    """0/1 vector marking which entities stay in the pool this epoch."""
    if dropout <= 0:
        return None
    keep = (torch.rand(n, device=device, generator=generator) >= dropout)
    return keep.float()
