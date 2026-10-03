"""HNC-GAT: hard-negative cross-graph attention for DTI.

Base architecture is DCGAT-DTI (Abir et al., Bioinformatics Advances 2026).
Three changes, each independently switchable so the ablation table maps
one-to-one onto flags:

  graph_mode = "global" | "batch"
      "batch"  reproduces DCGAT: thresholded cdist over the minibatch only.
      "global" uses the precomputed global kNN graph with neighbour expansion
               and a learned radius (common/graph.py).

  cns_mode   = "topk" | "soft" | "off"
      "off"    reproduces the released code, whose Gumbel mask is overwritten
               with ones. "soft" restores the paper's stated mechanism.
      "topk"   is ours (common/cns.py).

  contrastive = "hard" | "dcgat" | "none"
      "dcgat"  is their released loss verbatim; "hard" is HN-NT-Xent
               (common/losses.py).

Two defects in the released code are fixed here regardless of flags:

  1. `self.prot_proj` / `self.drug_proj` are called in DCGAT's forward
     (cognn_cross.py:415-416) but never defined in __init__, so the shipped
     GAT config raises AttributeError on the first training step. They are
     needed because the drug and protein branches emit 768-d and 1280-d
     embeddings respectively and the contrastive loss compares them directly.
  2. `update_maskbool` loops over the batch in Python; replaced by a scatter.
"""

from __future__ import annotations

import sys

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.nn import MLP

from .cns import CrossNeighbourhoodSelection
from .graph import AdaptiveRadius, build_edge_index, expand_batch
from .losses import HardNegativeNTXent, build_pair_mask, dcgat_contrastive
from .profiles import sample_keep

torch.set_float32_matmul_precision('medium')


def _get_gatconv():
    """Subclass of DCGAT's cross-modal GATConv (see common/gatconv.py).

    Same parameters and intra-graph maths as theirs, with the cross mask moved
    before the softmax and optional differentiable edge weights.
    """
    from .gatconv import MaskedCrossGATConv
    return MaskedCrossGATConv


class CrossGAT(nn.Module):
    """Intra- + cross-graph attention stack with selectable neighbour gating."""

    def __init__(self, drug_dim, prot_dim, drug_gat, prot_gat,
                 num_layers=2, cns_mode="topk", cns_tau=0.5, cns_top_k=16,
                 cns_hidden=256, mask_pre_softmax=True, concat=False):
        super().__init__()
        GATConv = _get_gatconv()
        self.num_layers = num_layers
        self.mask_pre_softmax = mask_pre_softmax

        d_heads, p_heads = drug_gat['heads'], prot_gat['heads']
        if concat:
            d_out, p_out = drug_gat['out_channels'], prot_gat['out_channels']
        else:
            # Same rule as DCGAT's GATMODEL.__init__ (module/GAT.py:32-34):
            # with concat=False the GAT output is added residually to the raw
            # embedding (x + x_org * alpha), so its width must equal the input
            # width. out_channels is therefore derived, and whatever value the
            # tuned best_params file carries is ignored in this mode - e.g.
            # random_balanced_GAT.yaml asks for 256 x 8 = 2048 against a 768-d
            # drug embedding, which would not broadcast.
            assert drug_dim % d_heads == 0, \
                f"drug_dim {drug_dim} not divisible by heads {d_heads}"
            assert prot_dim % p_heads == 0, \
                f"prot_dim {prot_dim} not divisible by heads {p_heads}"
            d_out, p_out = drug_dim // d_heads, prot_dim // p_heads
        self.out_dims = (d_out * d_heads, p_out * p_heads)

        self.drug_layers = nn.ModuleList([GATConv(
            in_channels_first=-1, in_channels_second=prot_dim,
            out_channels=d_out, heads=d_heads, dropout=drug_gat['dropout'],
            add_self_loops=drug_gat['add_self_loops'],
            mask_pre_softmax=mask_pre_softmax)])
        self.prot_layers = nn.ModuleList([GATConv(
            in_channels_first=-1, in_channels_second=drug_dim,
            out_channels=p_out, heads=p_heads, dropout=prot_gat['dropout'],
            add_self_loops=prot_gat['add_self_loops'],
            mask_pre_softmax=mask_pre_softmax)])
        for _ in range(num_layers - 1):
            self.drug_layers.append(GATConv(
                in_channels_first=d_out * d_heads,
                in_channels_second=p_out * p_heads,
                out_channels=d_out, heads=d_heads, dropout=drug_gat['dropout'],
                add_self_loops=drug_gat['add_self_loops'],
                mask_pre_softmax=mask_pre_softmax))
            self.prot_layers.append(GATConv(
                in_channels_first=p_out * p_heads,
                in_channels_second=d_out * d_heads,
                out_channels=p_out, heads=p_heads, dropout=prot_gat['dropout'],
                add_self_loops=prot_gat['add_self_loops'],
                mask_pre_softmax=mask_pre_softmax))

        self.cns = CrossNeighbourhoodSelection(
            drug_dim=drug_dim, prot_dim=prot_dim, hidden=cns_hidden,
            mode=cns_mode, tau=cns_tau, top_k=cns_top_k)
        self.last_sparsity = None

    def forward(self, x_drug, edge_drug, x_prot, edge_prot,
                w_drug=None, w_prot=None):
        mask = self.cns(x_drug, edge_drug, x_prot, edge_prot)
        self.last_sparsity = float((mask > 0).float().mean().detach())

        for i in range(self.num_layers):
            new_drug = self.drug_layers[i](
                x_drug, edge_drug, x_prot, maskbool=mask,
                edge_weight=w_drug, return_attention_weights=False)
            new_prot = self.prot_layers[i](
                x_prot, edge_prot, x_drug, maskbool=mask.t(),
                edge_weight=w_prot, return_attention_weights=False)
            if isinstance(new_drug, tuple):
                new_drug = new_drug[0]
            if isinstance(new_prot, tuple):
                new_prot = new_prot[0]
            x_drug, x_prot = new_drug, new_prot
        return x_drug, x_prot


class Net(pl.LightningModule):
    def __init__(self, cfg, dataset, network, optimizer, criterion,
                 GAT_params, fold_idx=None):
        super().__init__()
        self.cfg = cfg
        self.optimizer = optimizer
        self.fold_idx = fold_idx

        ours = cfg['module'].get('ours', {})
        self.graph_mode = ours.get('graph_mode', 'global')
        self.contrastive_mode = ours.get('contrastive', 'hard')
        self.lambda_ct = float(ours.get('lambda_ct', 1.0))
        self.knn_k = int(ours.get('knn_k', 10))
        self.max_degree = int(ours.get('max_degree', 32))
        self.n_hops = int(ours.get('n_hops', 1))

        raw_drug_dim, raw_prot_dim = network['drug_dim'], network['prot_dim']
        d_gat, p_gat = GAT_params['drug_gat'], GAT_params['prot_gat']
        concat = cfg['module']['GAT_params']['concat']['concat']

        # --- module 4: shared low-rank input projection -----------------
        # ChemBERTa is 768-d and ESM-2 is 1280-d, and every cost in this model
        # is linear or quadratic in those widths: the cross-attention einsum,
        # the intra-graph GAT, and a 2048-d MLP input. The two branches are
        # also on different scales, so the cross-attention compares vectors
        # from spaces of different width and variance.
        #
        # A learned linear map to a common width fixes both. It is *learned*,
        # not PCA, so the objective decides what to keep, and it is a single
        # matrix per modality - a rounding error next to the GAT it feeds.
        # embed_dim=0 disables it and reproduces the original widths, which is
        # what `dcgat_repro` and the default use; `with_proj` turns it on.
        self.embed_dim = int(ours.get('embed_dim', 0) or 0)
        if self.embed_dim:
            for name, heads in (("drug", d_gat['heads']), ("prot", p_gat['heads'])):
                if self.embed_dim % heads:
                    raise ValueError(
                        f"embed_dim {self.embed_dim} is not divisible by the "
                        f"{name} head count {heads}; with concat=False the GAT "
                        f"width is derived as embed_dim // heads")
            self.drug_in = nn.Linear(raw_drug_dim, self.embed_dim)
            self.prot_in = nn.Linear(raw_prot_dim, self.embed_dim)
            drug_dim = prot_dim = self.embed_dim
        else:
            self.drug_in = self.prot_in = None
            drug_dim, prot_dim = raw_drug_dim, raw_prot_dim

        self.cross_gat = CrossGAT(
            drug_dim, prot_dim, d_gat, p_gat,
            num_layers=int(ours.get('gat_layers', 2)),
            cns_mode=ours.get('cns_mode', 'topk'),
            cns_tau=float(ours.get('cns_tau', 0.5)),
            cns_top_k=int(ours.get('cns_top_k', 16)),
            mask_pre_softmax=bool(ours.get('mask_pre_softmax', True)),
            concat=concat)
        # take the widths CrossGAT actually built, not the config's, since
        # concat=False derives them from the embedding dims
        drug_out, prot_out = self.cross_gat.out_dims

        # --- fix (1): the projection heads DCGAT calls but never defines.
        # The contrastive loss compares drug embeddings (drug_out) against
        # protein embeddings (prot_out); without a shared space the matmul in
        # the loss is not even shape-valid.
        proj_dim = int(ours.get('proj_dim', 256))
        self.drug_proj = nn.Sequential(
            nn.Linear(drug_out, proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim))
        self.prot_proj = nn.Sequential(
            nn.Linear(prot_out, proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim))

        # --- module 7: neighbour interaction profiles -------------------
        # Two extra MLP inputs, populated per fold by attach_profiles(). The
        # width is reserved here so the checkpoint shape does not depend on
        # whether the training script got round to attaching them.
        self.use_profiles = bool(ours.get('profiles', False))
        self.pool_dropout = float(ours.get('pool_dropout', 0.0))
        self.profiles = None
        self._keep_drug = None
        self._keep_prot = None
        n_profile = 2 if self.use_profiles else 0

        if cfg['module']['GAT_params']['concat']['concat']:
            layers = [drug_dim + prot_dim + drug_out + prot_out + n_profile] \
                + network['layers'] + [network['output_dim']]
        else:
            layers = [drug_dim + prot_dim + n_profile] + network['layers'] \
                + [network['output_dim']]
        self.model = MLP(list(layers), dropout=network['dropout'])

        self.criterion = hydra.utils.instantiate(
            criterion, pos_weight=torch.tensor(1.0).float())
        self.hn_loss = HardNegativeNTXent(
            temperature=float(ours.get('temperature', 0.5)),
            beta=float(ours.get('beta', 1.0)))

        self.drug_radius = AdaptiveRadius(d_gat['threshold'])
        self.prot_radius = AdaptiveRadius(p_gat['threshold'])

        # populated by the training script before fit() when graph_mode=global
        self.drug_graph = None
        self.prot_graph = None
        self.X_drug_all = None
        self.X_target_all = None
        # metric spaces for graph construction; default to the features, which
        # is the original single-space behaviour
        self.X_drug_metric = None
        self.X_target_metric = None
        self.drug_metric = 'l2'
        self.prot_metric = 'l2'

        # counts batches whose graph collapsed to self-loops; a non-zero
        # value at the end of training means the radius is badly scaled and
        # the GAT was effectively an MLP for those batches
        self.degenerate_batches = 0
        self.total_graph_batches = 0
        # per-epoch history, saved with the run so training curves can be
        # plotted later without parsing TensorBoard event files
        self.history = {"epoch": [], "train_loss": [], "train_auc": [],
                        "val_loss": [], "val_auc": [], "lr": [],
                        "cns_sparsity": [], "radius_drug": [],
                        "radius_protein": []}

        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.test_auc = self.test_auprc = self.test_f1 = 0
        self.test_scores = None
        self.test_labels = None
        # validation predictions from the last validate() pass; used to pick
        # the F1 threshold so it is never tuned on the test set
        self.val_scores = None
        self.val_labels = None
        self.save_hyperparameters(cfg)

    # ------------------------------------------------------------------
    def attach_global_graphs(self, drug_graph, prot_graph,
                             X_drug_all, X_target_all,
                             X_drug_metric=None, X_target_metric=None,
                             drug_metric='l2', prot_metric='l2'):
        """Called once per fold, before training, when graph_mode='global'.

        `X_*_metric` are the coordinates the graph is built in, which need not
        be the features the GAT propagates. Passing Morgan fingerprints as the
        drug metric while leaving `X_drug_all` as ChemBERTa is the decoupling
        this model turns on by default.
        """
        self.drug_graph, self.prot_graph = drug_graph, prot_graph
        self.X_drug_all, self.X_target_all = X_drug_all, X_target_all
        self.X_drug_metric = (X_drug_all if X_drug_metric is None
                              else X_drug_metric)
        self.X_target_metric = (X_target_all if X_target_metric is None
                                else X_target_metric)
        self.drug_metric, self.prot_metric = drug_metric, prot_metric

    def attach_profiles(self, profiles):
        """Called once per fold when `profiles` is on (see common/profiles.py).

        Kept separate from the module tree at construction time because the
        neighbour tables and the training interaction matrix are properties of
        the fold, not of the architecture.
        """
        self.profiles = profiles
        if profiles is not None and not self.use_profiles:
            raise ValueError("profiles attached but ours.profiles is False; "
                             "the MLP has no input width reserved for them")

    def on_train_epoch_start(self):
        """Resample which training entities are in the pool this epoch.

        This is the cold-start simulation: an entity dropped here sends no
        messages and contributes to nobody's interaction profile for one
        epoch, which is exactly the condition a cold test entity's neighbours
        put the model in.
        """
        if self.pool_dropout > 0 and self.X_drug_all is not None:
            self._keep_drug = sample_keep(self.X_drug_all.size(0),
                                          self.pool_dropout, self.device)
            self._keep_prot = sample_keep(self.X_target_all.size(0),
                                          self.pool_dropout, self.device)

    def on_validation_epoch_start(self):
        # evaluation always sees the full pool
        self._keep_drug = self._keep_prot = None

    on_test_epoch_start = on_validation_epoch_start

    def init_radii_from_data(self, X_drug, X_target, percentile=5.0):
        """Set both neighbourhood radii from the metric space's own scale.

        Must be called before fit() whenever the config threshold was not
        tuned for these embeddings - otherwise the graph can come out empty
        and the radius never receives gradient (see AdaptiveRadius docstring).

        The radii are initialised in whichever space the graph is built in:
        Tanimoto distances live in [0, 1] while raw ESM distances run to ~20,
        so initialising a fingerprint graph from embedding distances would put
        the radius three orders of magnitude off and connect everything to
        everything. Returns the chosen radii for logging.
        """
        rd = self.drug_radius.init_from_data(
            self.X_drug_metric if self.X_drug_metric is not None else X_drug,
            percentile, metric=self.drug_metric)
        rp = self.prot_radius.init_from_data(
            self.X_target_metric if self.X_target_metric is not None else X_target,
            percentile, metric=self.prot_metric)
        return rd, rp

    # ------------------------------------------------------------------
    def _note_degenerate(self, ed, nd, ep, npr):
        self.total_graph_batches += 1
        if ed.size(1) <= nd or ep.size(1) <= npr:
            self.degenerate_batches += 1

    def _batch_graph(self, x, radius_module):
        """DCGAT's batch-local construction, with the threshold now learned."""
        radius = radius_module()
        d = torch.cdist(x, x, p=2)
        adj = torch.triu((d < radius), diagonal=1)
        src_i, dst_i = adj.nonzero(as_tuple=True)
        if src_i.numel() == 0:
            idx = torch.arange(x.size(0), device=x.device)
            return torch.stack([idx, idx]), torch.ones(x.size(0), device=x.device)
        w = torch.sigmoid((radius - d[src_i, dst_i]) / 0.5)
        return torch.stack([src_i, dst_i]), w

    def _prepare(self, x1, x2, drugs, targets):
        """Return node features, edge indices, weights and batch->node maps.

        In 'global' mode the node set is expanded with each entity's global
        kNN neighbours (drawn from TRAINING entities only), so a cold-start
        entity still has a real neighbourhood. Readout uses the first n_core
        nodes, which are exactly the batch's own entities.
        """
        if self.graph_mode == 'global' and self.drug_graph is not None:
            d_nodes, d_core, inv_drug = expand_batch(
                drugs, self.drug_graph, self.n_hops)
            p_nodes, p_core, inv_target = expand_batch(
                targets, self.prot_graph, self.n_hops)

            xd = self.X_drug_all[d_nodes].to(x1.device)
            xp = self.X_target_all[p_nodes].to(x2.device)
            md = self.X_drug_metric[d_nodes].to(x1.device)
            mp = self.X_target_metric[p_nodes].to(x2.device)

            # topology from the metric space, features from the embeddings
            ed, wd = build_edge_index(xd, self.drug_radius(), self.max_degree,
                                      metric_x=md, metric=self.drug_metric)
            ep, wp = build_edge_index(xp, self.prot_radius(), self.max_degree,
                                      metric_x=mp, metric=self.prot_metric)
            self._note_degenerate(ed, xd.size(0), ep, xp.size(0))
            # cold-start simulation: a dropped entity sends no messages this
            # epoch. Applied to the edge weight rather than the topology, so
            # the graph stays the same shape and only the evidence thins out.
            if self._keep_drug is not None:
                wd = wd * self._keep_drug[d_nodes][ed[0]]
                wp = wp * self._keep_prot[p_nodes][ep[0]]
            xd, xp = self._project(xd, xp)
            return xd, xp, ed, ep, wd, wp, inv_drug, inv_target, d_core, p_core

        # --- batch-local (DCGAT reproduction) ---
        # `drugs` holds GLOBAL entity ids, but x1 is the (B, D) batch tensor,
        # so global ids cannot index it. DCGAT handles this with a Python loop
        # that maps each id to the row of its first occurrence
        # (cognn_cross.py:512-533); this is the vectorised equivalent.
        uniq_d, inv_drug = torch.unique(drugs, return_inverse=True)
        uniq_p, inv_target = torch.unique(targets, return_inverse=True)

        rows = torch.arange(drugs.numel(), device=drugs.device)
        first_d = torch.full((uniq_d.numel(),), drugs.numel(),
                             dtype=torch.long, device=drugs.device)
        first_d.scatter_reduce_(0, inv_drug, rows, reduce="amin",
                                include_self=True)
        first_p = torch.full((uniq_p.numel(),), targets.numel(),
                             dtype=torch.long, device=targets.device)
        first_p.scatter_reduce_(0, inv_target, rows, reduce="amin",
                                include_self=True)

        xd, xp = x1[first_d], x2[first_p]
        # batch-local mode keeps DCGAT's construction, so the graph is built in
        # the embedding space regardless of the drug metric setting
        ed, wd = self._batch_graph(xd, self.drug_radius)
        ep, wp = self._batch_graph(xp, self.prot_radius)
        n_d, n_p = xd.size(0), xp.size(0)
        xd, xp = self._project(xd, xp)
        return xd, xp, ed, ep, wd, wp, inv_drug, inv_target, n_d, n_p

    def _project(self, xd, xp):
        """Low-rank input projection, or a no-op when embed_dim is 0."""
        if self.drug_in is None:
            return xd, xp
        return self.drug_in(xd), self.prot_in(xp)

    # ------------------------------------------------------------------
    def forward(self, x1, x2, x1_org, x2_org, drugs, targets, y):
        xd, xp, ed, ep, wd, wp, inv_drug, inv_target, d_core, p_core = \
            self._prepare(x1, x2, drugs, targets)

        hd, hp = self.cross_gat(xd, ed, xp, ep, w_drug=wd, w_prot=wp)

        # restrict to the entities actually present in this batch
        hd_core, hp_core = hd[:d_core], hp[:p_core]

        ct_loss = hd.new_zeros(())
        if self.contrastive_mode != 'none':
            pos_mask = build_pair_mask(inv_drug, inv_target, y,
                                       d_core, p_core)
            zd = self.drug_proj(hd_core)
            zp = self.prot_proj(hp_core)
            if self.contrastive_mode == 'hard':
                ct_loss = self.hn_loss(zd, zp, pos_mask)
            else:  # 'dcgat' - released loss, both directions summed
                ct_loss = dcgat_contrastive(zd, zp, pos_mask) \
                    + dcgat_contrastive(zp, zd, pos_mask.t())

        x1_g, x2_g = hd_core[inv_drug], hp_core[inv_target]

        # the residual/concat path mixes GAT output with the raw input, so the
        # raw side has to be projected too when embed_dim is on
        if self.drug_in is not None:
            x1_org, x2_org = self.drug_in(x1_org), self.prot_in(x2_org)

        if self.cfg['module']['GAT_params']['concat']['concat']:
            x1_f = torch.cat([x1_g, x1_org], dim=1)
            x2_f = torch.cat([x2_g, x2_org], dim=1)
        else:
            alpha = self.cfg['module']['GAT_params']['concat']['alpha']
            x1_f = x1_g + x1_org * alpha
            x2_f = x2_g + x2_org * alpha

        head = [x1_f, x2_f]
        if self.use_profiles:
            # what this drug's neighbours bind, and what binds this target's
            # neighbours - training labels only, and never this pair's own
            if self.profiles is None:
                head.append(x1_f.new_zeros(x1_f.size(0), 2))
            else:
                head.append(self.profiles(drugs, targets,
                                          self._keep_drug, self._keep_prot))

        scores = self.model(torch.cat(head, dim=1))
        return torch.squeeze(scores, dim=1), ct_loss

    # ------------------------------------------------------------------
    def _step(self, batch):
        x1, x2, y, drugs, targets = batch
        scores, ct = self(x1, x2, x1, x2, drugs, targets, y)
        loss = self.criterion(scores, y) + self.lambda_ct * ct
        return loss, scores, y

    def training_step(self, batch, batch_idx):
        loss, scores, y = self._step(batch)
        self.training_step_outputs.append(
            {"loss": loss.detach(), "scores": scores.detach(), "y": y})
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        loss, auc = self._epoch_end(self.training_step_outputs)
        self.training_step_outputs.clear()
        self.log_dict({"train_loss": loss, "train_auc": auc})
        h = self.history
        h["epoch"].append(int(self.current_epoch))
        h["train_loss"].append(float(loss))
        h["train_auc"].append(float(auc))
        h["lr"].append(float(self.optimizers().param_groups[0]["lr"])
                       if self.optimizers() else float("nan"))
        h["cns_sparsity"].append(self.cross_gat.last_sparsity)
        h["radius_drug"].append(float(self.drug_radius().detach()))
        h["radius_protein"].append(float(self.prot_radius().detach()))
        if self.cross_gat.last_sparsity is not None:
            self.log("cns_sparsity", self.cross_gat.last_sparsity)

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._step(batch)
        self.validation_step_outputs.append(
            {"loss": loss.detach(), "scores": scores.detach(), "y": y})
        return loss

    def on_validation_epoch_end(self):
        outs = self.validation_step_outputs
        if outs:
            vs = torch.cat([o["scores"] for o in outs]).cpu()
            self.val_scores = torch.sigmoid(vs)
            self.val_labels = torch.cat([o["y"] for o in outs]).cpu()
        loss, auc = self._epoch_end(outs)
        self.validation_step_outputs.clear()
        self.log_dict({"val_loss": loss, "val_auc": auc}, prog_bar=True)
        # only record during fit: train.py also calls trainer.validate()
        # separately to pick the F1 threshold, and that pass would otherwise
        # append a phantom epoch and desynchronise the history arrays
        in_fit = getattr(self.trainer.state, "fn", None) == "fit"
        if in_fit and not self.trainer.sanity_checking:
            self.history["val_loss"].append(float(loss))
            self.history["val_auc"].append(float(auc))

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._step(batch)
        self.test_step_outputs.append(
            {"loss": loss.detach(), "scores": scores.detach(), "y": y})
        return loss

    def on_test_epoch_end(self):
        outs = self.test_step_outputs
        scores = torch.cat([o["scores"] for o in outs]).cpu()
        y = torch.cat([o["y"] for o in outs]).cpu()
        # kept so the training script can write raw predictions out for the
        # dual-protocol evaluation and the seed-level significance tests
        self.test_scores = torch.sigmoid(scores).detach()
        self.test_labels = y.detach()

        self.test_auc = torchmetrics.classification.BinaryAUROC()(scores, y)
        self.test_auprc = torchmetrics.classification.BinaryAveragePrecision()(
            scores, y.long())
        self.test_f1 = torchmetrics.classification.BinaryF1Score()(scores, y)
        self.test_step_outputs.clear()
        self.log_dict({"test_auc": self.test_auc,
                       "test_auprc": self.test_auprc,
                       "test_f1": self.test_f1})

    @staticmethod
    def _epoch_end(outputs):
        if not outputs:
            return torch.tensor(0.0), torch.tensor(0.0)
        loss = torch.stack([o["loss"] for o in outputs]).mean()
        scores = torch.cat([o["scores"] for o in outputs]).cpu()
        y = torch.cat([o["y"] for o in outputs]).cpu()
        auc = torchmetrics.classification.BinaryAUROC()(scores, y)
        return loss, auc

    def configure_optimizers(self):
        name = self.optimizer['optimizer']
        kw = dict(lr=self.optimizer['lr'],
                  weight_decay=self.optimizer['weight_decay'])
        if name == 'Adam':
            opt = torch.optim.Adam(self.parameters(), **kw)
        elif name == 'SGD':
            opt = torch.optim.SGD(self.parameters(), momentum=0.9, **kw)
        elif name == 'RMSprop':
            opt = torch.optim.RMSprop(self.parameters(), momentum=0.9, **kw)
        else:
            print(f"optimizer {name} not recognized")
            sys.exit(1)
        sched = ReduceLROnPlateau(opt, mode='min', factor=0.1, patience=5)
        return {"optimizer": opt, "lr_scheduler": sched, "monitor": 'val_loss'}
