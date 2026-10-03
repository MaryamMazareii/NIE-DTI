"""Module 1 - Global adaptive graph construction.

DCGAT-DTI builds its drug/protein similarity graphs *inside each minibatch*:
`torch.cdist` over the <=128 entities present, thresholded at a hardcoded
distance (5.0 for drugs, 2.0 for proteins).  Two consequences:

  * graph topology depends on batch composition and ordering (the train
    dataloader also runs with shuffle=False), so the same entity gets a
    different neighbourhood every epoch;
  * a cold-start entity - which has no training interactions and therefore
    depends *entirely* on its neighbours for signal - is connected to
    whatever happened to land in its batch.

This module replaces that with a graph built once over the *full* entity set:

  * `GlobalKNNGraph` precomputes each entity's k nearest neighbours over all
    N entities (chunked cdist, so N can be large);
  * `expand_batch` pulls those neighbours into the batch as extra graph nodes
    even when they are not among the sampled pairs, so every entity sees its
    true neighbourhood regardless of batch composition;
  * the neighbourhood radius is *learned* (`AdaptiveRadius`) rather than fixed,
    which is the "adaptive graph construction" the DCGAT authors list as
    future work.

Readout is restricted to the original batch nodes; the pulled-in neighbours
only ever act as message sources.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn


def pairwise_dist(a: torch.Tensor, b: torch.Tensor,
                  metric: str = "l2") -> torch.Tensor:
    """Distance between every row of `a` and every row of `b`.

    'l2'       - Euclidean, what DCGAT uses on the raw embeddings.
    'tanimoto' - 1 - Tanimoto over binary fingerprints, bounded in [0, 1].
                 Used for the drug side, where measurement shows the embedding
                 metric ranks neighbours worse than fingerprint similarity
                 (see common/fingerprints.py).

    Keeping both behind one function means the radius, the kNN table and the
    per-batch edge construction all agree on what "distance" means; a mismatch
    between them would put the learned radius on a different scale from the
    graph it gates.
    """
    if metric == "l2":
        return torch.cdist(a, b, p=2)
    if metric == "tanimoto":
        inter = a @ b.t()
        pa = a.sum(1, keepdim=True)
        pb = b.sum(1, keepdim=True).t()
        union = pa + pb - inter
        # Two all-zero fingerprints are identical, so their similarity is 1 and
        # their distance 0; the 0/0 that falls out of the formula would
        # otherwise put an entity at maximum distance from itself. Entities
        # whose structure could not be parsed carry a zero vector, so this is
        # not hypothetical - the count is logged and stored in the run JSON.
        sim = torch.where(union > 0, inter / union.clamp_min(1e-12),
                          torch.ones_like(inter))
        return 1.0 - sim
    raise ValueError(f"unknown metric {metric!r}")


def chunked_knn(x: torch.Tensor, k: int, chunk: int = 1024,
                metric: str = "l2") -> torch.Tensor:
    """k nearest *non-self* neighbours by L2 distance over all rows of `x`.

    x : (N, D) float tensor of entity embeddings (the full set, not a batch)
    Returns (N, k) long tensor of neighbour indices.

    Chunked so the (N, N) distance matrix is never materialised - BindingDB
    has tens of thousands of entities.  Self-matches are removed by setting
    the diagonal to +inf before the topk, which is exact and avoids the
    per-row Python loop a post-hoc filter would need.
    """
    n = x.size(0)
    k_eff = min(k, n - 1) if n > 1 else 1
    out = torch.empty(n, k_eff, dtype=torch.long, device=x.device)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        d = pairwise_dist(x[start:stop], x, metric)     # (chunk, N)
        rows = torch.arange(start, stop, device=x.device) - start
        cols = torch.arange(start, stop, device=x.device)
        d[rows, cols] = float('inf')                    # mask self
        out[start:stop] = d.topk(k_eff, dim=1, largest=False).indices
    return out


class AdaptiveRadius(nn.Module):
    """Learned per-modality neighbourhood radius.

    DCGAT uses a fixed distance threshold picked by hand (5.0 for drugs, 2.0
    for proteins). Here the cutoff is a parameter: edge (i, j) is kept when
    d(i, j) < softplus(raw_radius).

    WHY THE INITIAL VALUE MATTERS.
    Those hand-picked thresholds are only meaningful at the embedding scale
    they were tuned on. Raw ESM-2 (1280-d) and ChemBERTa (768-d) vectors have
    typical pairwise L2 distances an order of magnitude larger, so a threshold
    of 5.0 admits *no* edges at all: the graph collapses to self-loops, the
    GAT degenerates to an MLP, and - because the fallback path is a constant -
    the radius receives no gradient and never recovers. The failure is silent;
    training proceeds and simply learns less.

    `init_from_data` therefore sets the starting radius from a percentile of
    the observed pairwise distances, so the graph begins at a sane density
    whatever the embedding scale, and gradient can move it from there.
    Use `init_radius` alone only to reproduce DCGAT's exact behaviour.
    """

    def __init__(self, init_radius: float):
        super().__init__()
        self.raw_radius = nn.Parameter(self._inv_softplus(init_radius))

    @staticmethod
    def _inv_softplus(value: float) -> torch.Tensor:
        # softplus(raw) == value at init; expm1 overflows for large values,
        # where softplus is effectively the identity
        v = float(value)
        if v > 20:
            return torch.tensor(v)
        return torch.log(torch.expm1(torch.tensor(v)))

    @torch.no_grad()
    def init_from_data(self, embeddings: torch.Tensor, percentile: float = 5.0,
                       max_sample: int = 2000, metric: str = "l2") -> float:
        """Set the radius to a percentile of observed pairwise distances.

        percentile=5 means roughly the nearest 5% of pairs start connected,
        which with `max_degree` capping gives a workable initial density.
        Returns the value it chose, for logging.
        """
        n = embeddings.size(0)
        if n > max_sample:
            idx = torch.randperm(n, device=embeddings.device)[:max_sample]
            sample = embeddings[idx]
        else:
            sample = embeddings
        d = pairwise_dist(sample, sample, metric)
        off = d[~torch.eye(d.size(0), dtype=torch.bool, device=d.device)]
        r = torch.quantile(off.float(), percentile / 100.0).item()
        r = max(r, 1e-3)
        self.raw_radius.copy_(self._inv_softplus(r).to(self.raw_radius.device))
        return r

    def forward(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_radius)


def csls_radius(d_to_pool: torch.Tensor, k: int) -> torch.Tensor:
    """Mean distance from each row to its k nearest pool entries.

    The local-scaling term of CSLS (Conneau et al., ICLR 2018). In high
    dimensions a few "hub" entities sit close to everything and appear in most
    neighbour lists while others appear in none; ranking by raw distance
    therefore hands the same hubs to every node. Subtracting each entity's own
    local density corrects that. Standard in cross-lingual retrieval; not, as
    far as we know, applied to DTI similarity graphs.
    """
    k_eff = min(k, d_to_pool.size(1))
    return d_to_pool.topk(k_eff, dim=1, largest=False).values.mean(dim=1)


def neighbour_weights(embeddings: torch.Tensor, neighbours: torch.Tensor,
                      metric: str = "l2", chunk: int = 1024) -> torch.Tensor:
    """Similarity weight for every edge in a kNN table.

    Returns (N, k) in [0, 1]. Tanimoto distances are already bounded, so the
    similarity is exactly `1 - d`. L2 distances are unbounded and their scale
    is arbitrary, so they go through a Gaussian kernel whose bandwidth is the
    median observed distance - a data-driven choice rather than a constant
    that would mean something different for every embedding.
    """
    n, k = neighbours.shape
    out = torch.empty(n, k, device=embeddings.device)
    sigma = None
    if metric != "tanimoto":
        m = min(n, 512)
        idx = torch.randperm(n, device=embeddings.device)[:m]
        sample = pairwise_dist(embeddings[idx], embeddings[idx], metric)
        off = sample[~torch.eye(m, dtype=torch.bool, device=sample.device)]
        sigma = off.median().clamp_min(1e-6)

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        nbr = neighbours[start:stop]                        # (c, k)
        src = embeddings[start:stop].unsqueeze(1)           # (c, 1, D)
        dst = embeddings[nbr]                               # (c, k, D)
        if metric == "tanimoto":
            inter = (src * dst).sum(-1)
            union = src.sum(-1) + dst.sum(-1) - inter
            out[start:stop] = torch.where(
                union > 0, inter / union.clamp_min(1e-12),
                torch.ones_like(inter))
        else:
            d = (src - dst).pow(2).sum(-1).sqrt()
            out[start:stop] = torch.exp(-d / sigma)
    return out


class GlobalKNNGraph:
    """Precomputed global kNN neighbour table for one modality.

    IMPORTANT - built over TRAINING entities only.

    DCGAT builds its graph inside each minibatch, so during training an entity
    can only ever receive messages from other entities in the same training
    batch. Replacing that with a graph over *all* entities would quietly make
    the model transductive: a training drug could receive messages from a
    held-out test drug, and under a cold-start split that is exactly the
    information the split is meant to withhold. Cold-start numbers would go
    up for the wrong reason and a reviewer would be right to call it leakage.

    So `fit_ids` restricts the neighbour pool to entities seen in training.
    At query time a cold entity attaches to its nearest *training* neighbours,
    which is both inductive and the realistic deployment case: a new compound
    is interpreted by reference to known compounds.

    No labels enter the graph either way - only ESM/ChemBERTa embeddings.
    """

    @staticmethod
    def cache_key(embeddings, fit_ids, k, metric="l2", hubness="none"):
        """Stable id for (embedding matrix, training pool, k, metric).

        The kNN table depends only on those four things, so across the ~360
        runs of the grid the same fold recomputes an identical table dozens of
        times. Hashing a subsample of the embeddings plus the exact fit_ids is
        enough to key it safely - the fit_ids are what differ between folds.

        `metric` is part of the key because the same matrix ranks neighbours
        differently under L2 and Tanimoto; without it a fingerprint table would
        silently load an embedding table left over from an earlier run.
        """
        h = hashlib.sha1()
        h.update(str(tuple(embeddings.shape)).encode())
        h.update(str(int(k)).encode())
        h.update(str(metric).encode())
        h.update(str(hubness).encode())
        sample = embeddings[::max(1, embeddings.size(0) // 64)].float().cpu()
        h.update(sample.numpy().tobytes())
        h.update(fit_ids.sort().values.cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    @classmethod
    def load_or_build(cls, embeddings, fit_ids, k=10, chunk=1024,
                      cache_dir=None, metric="l2", hubness="none"):
        """Build the kNN table, reusing a cached one when available."""
        if cache_dir is None:
            return cls(embeddings, fit_ids, k, chunk, metric, hubness)
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = cls.cache_key(embeddings, fit_ids, k, metric, hubness)
        path = cache_dir / f"knn_{key}.pt"
        obj = cls.__new__(cls)
        if path.exists():
            blob = torch.load(path, map_location=embeddings.device)
            obj.k = k
            obj.metric = metric
            obj.hubness = hubness
            obj.n_total = embeddings.size(0)
            obj.device = embeddings.device
            obj.fit_ids = blob["fit_ids"].to(embeddings.device)
            obj.neighbours = blob["neighbours"].to(embeddings.device)
            return obj
        built = cls(embeddings, fit_ids, k, chunk, metric, hubness)
        torch.save({"neighbours": built.neighbours.cpu(),
                    "fit_ids": built.fit_ids.cpu()}, path)
        return built

    def __init__(self, embeddings: torch.Tensor, fit_ids: torch.Tensor,
                 k: int = 10, chunk: int = 1024, metric: str = "l2",
                 hubness: str = "none"):
        self.k = k
        self.metric = metric
        self.hubness = hubness
        self.device = embeddings.device
        self.n_total = embeddings.size(0)

        fit_ids = torch.as_tensor(fit_ids, device=embeddings.device).long().unique()
        self.fit_ids = fit_ids
        pool = embeddings[fit_ids]                       # (F, D)

        # neighbours of every entity, chosen from the training pool only
        k_eff = min(k, max(pool.size(0) - 1, 1))
        nbr = torch.empty(self.n_total, k_eff, dtype=torch.long,
                          device=embeddings.device)
        is_fit = torch.zeros(self.n_total, dtype=torch.bool,
                             device=embeddings.device)
        is_fit[fit_ids] = True
        # position of each entity within `pool`, or -1 if it is not in it
        pos_in_pool = torch.full((self.n_total,), -1, dtype=torch.long,
                                 device=embeddings.device)
        pos_in_pool[fit_ids] = torch.arange(fit_ids.numel(),
                                            device=embeddings.device)

        # CSLS needs each pool entity's own local density before any ranking,
        # so it costs one extra pass over the pool-to-pool distances
        r_pool = None
        if hubness == "csls":
            r_pool = torch.empty(pool.size(0), device=embeddings.device)
            for start in range(0, pool.size(0), chunk):
                stop = min(start + chunk, pool.size(0))
                d = pairwise_dist(pool[start:stop], pool, metric)
                rows = torch.arange(stop - start, device=embeddings.device)
                d[rows, torch.arange(start, stop, device=embeddings.device)] = \
                    float('inf')
                r_pool[start:stop] = csls_radius(d, k_eff)

        for start in range(0, self.n_total, chunk):
            stop = min(start + chunk, self.n_total)
            d = pairwise_dist(embeddings[start:stop], pool, metric)  # (chunk, F)
            # a training entity must not be its own neighbour; a test entity
            # is not in the pool at all, so nothing to mask
            rows = torch.arange(start, stop, device=embeddings.device)
            selfpos = pos_in_pool[rows]
            has_self = selfpos >= 0
            if has_self.any():
                d[has_self.nonzero(as_tuple=True)[0],
                  selfpos[has_self]] = float('inf')
            if r_pool is not None:
                # 2d - r_query - r_pool: penalises pool hubs that are close to
                # everything, promotes entities that are close only to this one
                r_q = csls_radius(d, k_eff).unsqueeze(1)
                d = 2 * d - r_q - r_pool.unsqueeze(0)
            idx = d.topk(k_eff, dim=1, largest=False).indices    # into pool
            nbr[start:stop] = fit_ids[idx]                       # back to global

        self.neighbours = nbr

    def to(self, device):
        self.neighbours = self.neighbours.to(device)
        self.fit_ids = self.fit_ids.to(device)
        self.device = device
        return self


def expand_batch(batch_ids: torch.Tensor, graph: GlobalKNNGraph,
                 n_hops: int = 1):
    """Expand a batch's entity ids with their global kNN neighbours.

    batch_ids : (B,) long, *global* entity ids present in this batch
                (may contain duplicates; deduplicated here)
    Returns
      node_ids  : (M,) long, global ids of every node in the expanded graph.
                  The first `n_core` entries are exactly the unique batch
                  entities, in sorted order, so readout can slice them off.
      n_core    : int, number of original batch entities
      inv       : (B,) long, index into node_ids[:n_core] for each input row
    """
    core, inv = torch.unique(batch_ids, return_inverse=True)
    n_core = core.numel()

    frontier = core
    collected = [core]
    seen = core
    for _ in range(n_hops):
        nbr = graph.neighbours[frontier].reshape(-1)
        nbr = torch.unique(nbr)
        # keep only genuinely new nodes so node_ids stays deduplicated
        mask = ~torch.isin(nbr, seen)
        nbr = nbr[mask]
        if nbr.numel() == 0:
            break
        collected.append(nbr)
        seen = torch.cat([seen, nbr])
        frontier = nbr

    node_ids = torch.cat(collected)
    return node_ids, n_core, inv


def build_edge_index(x: torch.Tensor, radius: torch.Tensor,
                     max_degree: int = 0, tau: float = 0.5,
                     metric_x: torch.Tensor = None, metric: str = "l2"):
    """Edge index over the expanded node set, plus differentiable weights.

    x        : (M, D) node features of the expanded node set
    radius   : scalar tensor from AdaptiveRadius
    max_degree : if > 0, cap each node's degree at this many nearest
                 neighbours (keeps dense similarity regions from dominating)
    tau      : softness of the radius gate
    metric_x : (M, F) coordinates in the *metric* space, when that differs from
               the feature space. Passing the drug fingerprints here is what
               makes the graph reflect chemical similarity while the GAT keeps
               propagating the ChemBERTa features. Defaults to `x`, which
               reproduces the original single-space behaviour.

    Returns (edge_index (2, E), edge_weight (E,)).

    The topology is hard - `d < radius` - but the *weight* on each surviving
    edge is `sigmoid((radius - d) / tau)`, which is differentiable in radius.
    Without this the radius parameter would never receive a gradient and
    "learned radius" would be a claim the code does not support.
    """
    coords = x if metric_x is None else metric_x
    d = pairwise_dist(coords, coords, metric)
    m = x.size(0)
    eye = torch.eye(m, dtype=torch.bool, device=x.device)
    adj = (d < radius) & ~eye

    if max_degree > 0 and m > max_degree:
        masked = d.masked_fill(~adj, float('inf'))
        idx = masked.topk(min(max_degree, m), dim=1, largest=False).indices
        keep = torch.zeros_like(adj)
        keep.scatter_(1, idx, True)
        adj = adj & keep

    src_i, dst_i = adj.nonzero(as_tuple=True)
    if src_i.numel() == 0:
        # degenerate batch (radius collapsed): self-loops keep edge_index valid
        self_idx = torch.arange(m, device=x.device)
        return (torch.stack([self_idx, self_idx]),
                torch.ones(m, device=x.device))

    weight = torch.sigmoid((radius - d[src_i, dst_i]) / tau)
    return torch.stack([src_i, dst_i]), weight
