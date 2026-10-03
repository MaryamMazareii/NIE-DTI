"""Single entry point for every experiment in the grid.

One invocation = one cell of the results table. Results land under
<dataset>/results/run_*.json, one file per run, so aggregation and the paired
significance tests can be re-run without retraining anything.

Splitting is delegated to the DCGAT-DTI repo, which for Yamanishi_08 and Luo
reads DTI-LM's precomputed fold CSVs. That is deliberate: using the same fold
files as DCGAT and DTI-LM makes their published numbers legitimately
comparable to ours and removes split construction as a source of
disagreement. BindingDB and DrugBank have no published fold files, so their
splits are constructed at run time and the seed is the replication unit.

Replication unit per dataset:
  bindingdb, drugbank   -> --seed 0..4   (5 seeds)
  yamanishi, luo        -> --fold 1..10  (DTI-LM's folds)

Examples
--------
  python train.py --dataset bindingdb --split random    --balance balanced   --variant full --seed 0
  python train.py --dataset luo       --split cold_drug --balance unbalanced --variant dcgat_repro --fold 1
  python train.py --dataset yamanishi --split cold_drug --balance unbalanced --variant no_hardneg  --fold 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# must run before any torch.load of the shipped feature files
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.compat import install_numpy2_unpickle_shim
install_numpy2_unpickle_shim()

HERE = Path(__file__).resolve().parent
DCGAT = HERE.parent / "DCGAT-DTI"
# DCGAT's modules import each other by bare name ("from utils import utils"),
# so its root has to be on sys.path rather than imported as a package.
sys.path.insert(0, str(DCGAT))
sys.path.insert(0, str(HERE))

DATASETS = ["bindingdb", "drugbank", "yamanishi", "luo"]
SPLITS = ["random", "cold_drug", "cold_target"]
BALANCES = ["balanced", "unbalanced"]

# Ablation ladder. Each variant flips exactly one thing relative to `full`,
# so the contribution of each module is isolated.
# Measured on Yamanishi cold-drug, five folds, --val-mode inherit, against the
# DCGAT reproduction at AUROC 0.6531 +/- 0.0131 / AUPRC 0.4049 +/- 0.0101:
#
#   embed_dim=256, pool_dropout=0.2   AUPRC 0.3354 (fold 1)   both harmful
#   embed_dim=0                       AUPRC 0.3916 (fold 1)
#   pool_dropout=0                    AUPRC 0.3983 (fold 1)
#   embed_dim=0, pool_dropout=0       AUROC 0.7133 +/- 0.0240
#                                     AUPRC 0.4034 +/- 0.0160
#
# The projection compressed frozen 768-d and 1280-d features the model cannot
# re-learn, and pool dropout removed a fifth of the neighbourhood the method
# depends on. Both are off by default and kept as `with_proj` / `with_coldsim`
# variants so the cost of each is on the record rather than assumed.
#
# Note this ends the efficiency claim: at embed_dim=0 the model is 10.55 M
# parameters against the baseline's 9.63 M, and peak memory 1.00 GB against
# 0.44 GB. What survives is the ranking gain - AUROC +0.060, positive on all
# five folds, paired t p ~ 0.003 - with AUPRC unchanged.
_OURS = dict(drug_metric="ecfp", embed_dim=0, profiles=True,
             pool_dropout=0.0, hubness="csls")


def _v(**overrides):
    """A variant is `full` with a named set of overrides - so every row of the
    ablation table differs from `full` in exactly the columns it names."""
    d = dict(_OURS)
    d.update(overrides)
    return d


VARIANTS = {
    # ours, everything on
    "full":           _v(graph_mode="global", cns_mode="topk", contrastive="hard"),
    # DCGAT as released: batch-local graph, CNS disabled, their loss, one
    # embedding serving as both feature and metric, full-width MLP, and none
    # of the neighbourhood machinery
    "dcgat_repro":    _v(graph_mode="batch",  cns_mode="off",  contrastive="dcgat",
                         drug_metric="embedding", embed_dim=0, profiles=False,
                         pool_dropout=0.0, hubness="none"),
    # -- single-module ablations off `full` --
    "no_globalgraph": _v(graph_mode="batch",  cns_mode="topk", contrastive="hard"),
    "no_cns":         _v(graph_mode="global", cns_mode="off",  contrastive="hard"),
    "no_hardneg":     _v(graph_mode="global", cns_mode="topk", contrastive="dcgat"),
    "no_contrastive": _v(graph_mode="global", cns_mode="topk", contrastive="none"),
    # -- isolates the metric/feature decoupling: identical in every respect
    #    except that the drug graph is built from ChemBERTa distances rather
    #    than fingerprint similarity. This is the ablation for module 5.
    "no_ecfp":        _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                         drug_metric="embedding"),
    # -- the low-rank projection, switched back ON. It is off in `full`
    #    because it cost 0.077 AUPRC, so this variant measures that cost
    #    rather than assuming it; it is also the configuration the
    #    efficiency claim would have rested on (2.02 M parameters).
    "with_proj":      _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                         embed_dim=256),
    # -- module 7: the neighbours' interaction evidence. Crossed with
    #    `no_ecfp` this measures the claim the classical neighbour methods
    #    could not make - that the profile is only as good as the metric
    #    underneath it.
    "no_profiles":    _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                         profiles=False),
    "no_ecfp_profiles": _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                           drug_metric="embedding", profiles=True),
    # -- cold-start simulation, switched back ON. Thinning the pool was meant
    #    to stop the model leaning on neighbourhood evidence it will not have
    #    at test time; measured, it removed a fifth of the neighbourhood the
    #    method runs on and cost accuracy, so `full` trains on the full pool.
    "with_coldsim":   _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                         pool_dropout=0.2),
    # -- hubness correction off --
    "no_csls":        _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                         hubness="none"),
    # -- `full` with the values tune.py picked on yamanishi cold-drug
    #    validation (knn_k 20, cns_top_k 8, beta 2.0; max_degree kept its
    #    default because the sweep chose it). A separate variant, not a new
    #    default, because the sweep's own evidence is weak: it measured the
    #    identical default configuration four times, once per parameter, and
    #    got 0.3365 / 0.4116 / 0.3757 / 0.3924 - a 0.076 spread with nothing
    #    changed. Until this variant is run against `full` on all ten folds,
    #    adopting these values would be fitting run-to-run noise.
    "full_tuned":     _v(graph_mode="global", cns_mode="topk", contrastive="hard",
                         knn_k=20, max_degree=32, cns_top_k=8, beta=2.0),
    # -- CNS variant: the paper's stated mechanism, restored --
    "cns_soft":       _v(graph_mode="global", cns_mode="soft", contrastive="hard"),
    # -- isolates the mask-placement correction: same top-k selection, but
    #    applied after the softmax the way DCGAT does it. Measured on random
    #    inputs this retains only ~27% of the cross-attention mass, so this
    #    variant is what shows the correction is doing the work rather than
    #    the selection itself.
    "mask_postsoftmax": _v(graph_mode="global", cns_mode="topk",
                           contrastive="hard", mask_pre_softmax=False),
}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--balance", required=True, choices=BALANCES)
    p.add_argument("--variant", default="full", choices=sorted(VARIANTS))
    p.add_argument("--seed", type=int, default=0,
                   help="replication unit for bindingdb/drugbank")
    p.add_argument("--fold", type=int, default=1,
                   help="replication unit for yamanishi/luo (1..10)")
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30,
                   help="early-stopping patience on val_auc. 30 matches the "
                        "baseline's own callback config "
                        "(DCGAT-DTI/configs/callbacks/default.yaml); an "
                        "earlier default of 15 stopped runs 15 epochs sooner "
                        "than the published setup and cost roughly 0.13 AUPRC "
                        "on the Yamanishi cold-drug reproduction")
    p.add_argument("--min-delta", type=float, default=5.0e-5,
                   help="minimum val_auc improvement that counts, also from "
                        "the baseline's callback config")
    p.add_argument("--batch-size", type=int, default=None,
                   help="overrides the tuned batch size; leave unset to use "
                        "DCGAT's per-dataset value (128-1280)")
    p.add_argument("--num-workers", type=int, default=0)
    # None means "whatever the variant says", so a tuned variant can carry its
    # own values instead of being silently overwritten by an argparse default
    p.add_argument("--knn-k", type=int, default=None)
    p.add_argument("--max-degree", type=int, default=None)
    p.add_argument("--beta", type=float, default=None,
                   help="hard-negative concentration; 0 = uniform negatives")
    p.add_argument("--lambda-ct", type=float, default=None)
    p.add_argument("--cns-top-k", type=int, default=None)
    p.add_argument("--out-root", default=None,
                   help="write results, checkpoints and logs under this "
                        "directory instead of the dataset folder. tune.py "
                        "uses it so a sweep can never overwrite a grid cell.")
    p.add_argument("--radius-init", choices=["data", "config"], default="data",
                   help="'data' picks the initial neighbourhood radius from a "
                        "percentile of observed distances; 'config' uses "
                        "DCGAT's hand-tuned threshold, which is only valid at "
                        "their embedding scale")
    p.add_argument("--radius-percentile", type=float, default=5.0)
    p.add_argument("--val-mode", choices=["cold", "inherit"], default="cold",
                   help="'cold' re-derives the validation split so it matches "
                        "the test condition (holds out whole entities under a "
                        "cold split); 'inherit' keeps the released "
                        "preprocessing's warm 1%% sample of training pairs, "
                        "whose AUC saturates and cannot select for cold-start "
                        "performance")
    p.add_argument("--val-frac", type=float, default=0.15,
                   help="fraction held out for validation when --val-mode "
                        "cold; 0.15 is the value DCGAT's own commented-out "
                        "block used")
    p.add_argument("--drug-metric", choices=["ecfp", "embedding"], default=None,
                   help="space the drug graph is built in. 'ecfp' uses Morgan "
                        "fingerprint Tanimoto (shipped for luo/yamanishi, "
                        "RDKit from SMILES otherwise) while the GAT keeps "
                        "propagating ChemBERTa; 'embedding' reproduces DCGAT's "
                        "single-space behaviour. Default: the variant's value")
    p.add_argument("--embed-dim", type=int, default=None,
                   help="width of the shared low-rank input projection "
                        "(0 disables it and runs at the raw 768/1280 widths). "
                        "Must divide both head counts. Default: the variant's")
    p.add_argument("--pool-dropout", type=float, default=None,
                   help="fraction of training entities dropped from the "
                        "neighbour pool each epoch (cold-start simulation). "
                        "0 disables. Default: the variant's value")
    p.add_argument("--hubness", choices=["none", "csls"], default=None,
                   help="local-scaling correction when ranking neighbours; "
                        "'csls' stops hub entities from appearing in every "
                        "neighbour list. Default: the variant's value")
    p.add_argument("--best-params", default=None,
                   help="best_params file to overlay (default: the one "
                        "DCGAT's own training config uses for this dataset; "
                        "'none' to use the config verbatim)")
    p.add_argument("--precision", default="32",
                   choices=["32", "16-mixed", "bf16-mixed"],
                   help="bf16-mixed roughly halves activation memory and "
                        "speeds up matmuls on Blackwell. The numerically "
                        "sensitive parts (contrastive losses, masked softmax) "
                        "are pinned to fp32 regardless, but this path has not "
                        "been run on a GPU here - verify one cell against a "
                        "precision=32 run before using it for the grid.")
    p.add_argument("--dry-run", action="store_true",
                   help="2 epochs, for wiring checks")
    p.add_argument("--no-resume", action="store_true",
                   help="ignore any existing result/checkpoint and start clean")
    return p.parse_args()


def build_cfg(args):
    """Assemble the config for this run from the dataset's own configs/.

    Order matters: DCGAT's tuned hyperparameters are overlaid first, then our
    CLI flags. That way `dcgat_repro` runs on the settings they actually
    published (their batch sizes range 128-1280, which changes both the number
    of contrastive negatives and, in batch mode, the graph size), while our
    flags still win where we deliberately differ.
    """
    import yaml
    from common.best_params import apply_best_params, resolve
    with open(HERE / args.dataset / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    bp = resolve(args.dataset, DCGAT, args.best_params)
    if bp is not None:
        apply_best_params(cfg, bp)

    prefold = cfg.get("split_mode") == "prefold"
    if prefold:
        from prepare_data import resolve_fold
        cfg = resolve_fold(cfg, args.split, args.balance, args.fold)
    else:
        cfg["datamodule"]["splitting"]["splitting_strategy"] = args.split
        cfg["datamodule"]["splitting"]["balanced"] = (args.balance == "balanced")
        cfg["datamodule"]["splitting"]["seed"] = args.seed

    if args.batch_size is not None:
        cfg["datamodule"]["dm_cfg"]["batch_size"] = args.batch_size
    cfg["datamodule"]["dm_cfg"]["num_workers"] = args.num_workers
    cfg["trainer"]["max_epochs"] = 2 if args.dry_run else args.max_epochs

    ours = dict(VARIANTS[args.variant])
    ours.setdefault("knn_k", 10)
    ours.setdefault("max_degree", 32)
    ours.setdefault("beta", 1.0)
    ours.setdefault("lambda_ct", 1.0)
    ours.setdefault("cns_top_k", 16)
    # explicit flags win over the variant's defaults
    for _flag in ("knn_k", "max_degree", "beta", "lambda_ct", "cns_top_k"):
        if getattr(args, _flag) is not None:
            ours[_flag] = getattr(args, _flag)
    if args.drug_metric is not None:
        ours["drug_metric"] = args.drug_metric
    if args.embed_dim is not None:
        ours["embed_dim"] = args.embed_dim
    if args.pool_dropout is not None:
        ours["pool_dropout"] = args.pool_dropout
    if args.hubness is not None:
        ours["hubness"] = args.hubness
    cfg["module"]["ours"] = ours
    return cfg, prefold


def select_fold(DTI, fold):
    """The fold's own train/test partition, from DCGAT's ten-fold dict.

    DCGAT's Yamanishi and Luo preprocessing ignores the fold named in the
    config and returns all ten folds at once, keyed 0-9. This used to be
    `DTI = DTI[0]`, which picked fold 1 whatever --fold said: every
    Yamanishi and Luo "fold" was fold 1 again, differing only in its random
    1% validation subset. The ten folds are genuinely different - test sets
    of 3,305-3,994 pairs at priors 0.073-0.106 on Yamanishi cold-drug - so a
    fold index that does not reach the data is a replication design that
    does not exist.
    """
    if not isinstance(DTI, dict):
        return DTI
    if fold is None:
        raise ValueError("preprocessing returned a fold dict but no --fold "
                         "was given; refusing to guess which fold to use")
    key = int(fold) - 1
    if key not in DTI:
        raise KeyError(f"--fold {fold} not in preprocessed folds "
                       f"{sorted(k + 1 for k in DTI)}")
    return DTI[key]


def test_set_fingerprint(dataset):
    """Short hash of the test pairs, so replicates can be checked distinct."""
    import hashlib
    te = dataset["test"]
    cols = [c for c in te.columns if c not in ("label", "indicator")][:2]         if hasattr(te, "columns") else None
    if cols:
        rows = sorted(map(tuple, te[cols].astype(str).values.tolist()))
    else:
        rows = sorted(map(str, te))
    return hashlib.md5(str(rows).encode()).hexdigest()[:12]


def warn_protocol_mismatch(out_dir, val_mode):
    """Say so, loudly, before adding a run under a different protocol.

    A results directory holding both `cold` and `inherit` runs cannot be
    aggregated: the difference between two rows would be partly the model and
    partly the validation protocol, so aggregate.py refuses such a mixture
    outright. That refusal arrives at the end of a long grid, though, while
    this arrives before the run starts - which is when it is still cheap to
    fix.

    The usual cause is a hand-run `python train.py ...` next to a grid: the
    grid passes --val-mode explicitly, and a bare command takes this script's
    default instead.
    """
    import json as _json
    res = out_dir / "results"
    if not res.is_dir():
        return
    other = []
    for p in sorted(res.glob("run_*.json")):
        try:
            with open(p) as fh:
                rec = _json.load(fh)
        except (OSError, ValueError):
            continue
        if rec.get("val_mode") and rec["val_mode"] != val_mode:
            other.append((p.name, rec["val_mode"]))
    if not other:
        return
    modes = sorted({m for _, m in other})
    print(f"\n[val] WARNING: this run uses --val-mode {val_mode}, but "
          f"{len(other)} result(s) already in {res.name}/ used "
          f"{'/'.join(modes)}.")
    print(f"[val]          aggregate.py will refuse to build tables from the "
          f"mixture. Match the existing protocol, or write elsewhere with "
          f"--out-root.")
    print(f"[val]          e.g. {other[0][0]} ({other[0][1]})\n")


def rebuild_validation(dataset, split, mode="cold", frac=0.15, seed=0):
    """Re-derive the validation split so it matches the test condition.

    WHY THIS EXISTS.

    DCGAT-DTI's preprocessing contains a block that builds a cold-aware
    validation set - for a drug-cold split it holds out 15% of the training
    *drugs*, so validation measures the same thing the test set does. In the
    released code that block is commented out
    (utils/process_yamanishi.py:50-73, utils/process_luo.py likewise) and what
    runs instead is

        train_data['indicator'] = np.where(np.random.rand(len(train_data))
                                           < 0.01, 2, ...)

    a random 1% of training *pairs*, which are warm: their drugs are all seen
    in training. Measured on Yamanishi cold-drug that leaves 320 validation
    pairs whose AUC sits at 0.988-0.997 for the whole run, while cold test
    AUROC is around 0.60-0.70. Both the early-stopping decision and the
    choice of which checkpoint to keep are therefore driven by a saturated
    metric that is uncorrelated with the quantity being reported.

    This restores the intended behaviour. Held-out entities leave the training
    split entirely, so they are absent from the neighbour pool and from the
    interaction-profile matrix as well - validation entities are cold in the
    same sense test entities are, not merely unseen in the pair list.

    mode="inherit" keeps the released behaviour so the effect stays
    measurable; it is what `--val-mode inherit` reproduces.

    BindingDB and DrugBank are unaffected either way: their splits are built
    at run time by utils.py, which partitions on unique entity ids and already
    yields a cold validation set.
    """
    import pandas as pd

    n_before = (len(dataset["train"]), len(dataset["val"]))
    if mode == "inherit":
        return (f"inherited from the preprocessing: {n_before[1]} validation "
                f"pairs (released behaviour - warm, and only ~1% of train)")

    pool = pd.concat([dataset["train"], dataset["val"]])
    rng = np.random.default_rng(seed)

    if split in ("cold_drug", "cold_target"):
        col = 0 if split == "cold_drug" else 1
        kind = "drugs" if split == "cold_drug" else "targets"
        ents = pool.iloc[:, col].unique()
        n_hold = max(1, int(round(len(ents) * frac)))
        held = set(rng.choice(ents, n_hold, replace=False).tolist())
        mask = pool.iloc[:, col].isin(held)
        detail = (f"held out {n_hold}/{len(ents)} training {kind} "
                  f"({frac:.0%}); validation entities are cold, as in test")
    else:
        # warm split: the test pairs are warm too, so pairs are the right unit
        mask = rng.random(len(pool)) < frac
        detail = f"held out {frac:.0%} of training pairs (warm, as in test)"

    dataset["val"] = pool[mask]
    dataset["train"] = pool[~mask]
    if len(dataset["val"]) == 0 or len(dataset["train"]) == 0:
        raise SystemExit(f"validation rebuild produced an empty split "
                         f"({len(dataset['train'])} train, "
                         f"{len(dataset['val'])} val) - lower --val-frac")
    return (f"rebuilt: {detail}. train {n_before[0]} -> "
            f"{len(dataset['train'])}, val {n_before[1]} -> "
            f"{len(dataset['val'])}")


def load_data(cfg, args, prefold):
    """Cached preprocessing if available, otherwise run it and cache."""
    from prepare_data import build as build_cache
    from prepare_data import load as load_cache

    variant = (f"{args.split}_{args.balance}_fold{args.fold}"
               if prefold else "base")
    cached = load_cache(args.dataset, variant)
    if cached is None:
        print(f"[data] no cache for {args.dataset}/{variant}; building "
              f"(BindingDB parses a 6.1 GB TSV - this is slow, but once only)")
        build_cache(args.dataset,
                    args.split if prefold else None,
                    args.balance if prefold else None,
                    args.fold if prefold else None)
        cached = load_cache(args.dataset, variant)
    return cached["X_drug"], cached["X_target"], cached["DTI"]


def main():
    args = parse_args()
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    from common.dataloader import UNIDataModule
    from common.evaluate import evaluate_both, evaluate_full, tune_threshold
    from common.graph import GlobalKNNGraph
    from common.model import Net
    from common.resume import (atomic_write_json, cleanup_partial,
                               find_resume_checkpoint, is_complete)

    pl.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg, prefold = build_cfg(args)
    from common.best_params import resolve as resolve_best_params
    _bp = resolve_best_params(args.dataset, DCGAT, args.best_params)
    bp_name = _bp.name if _bp is not None else None
    root = Path(args.out_root) if args.out_root else (HERE.parent / "Results")
    if not root.is_absolute():
        root = HERE / root
    out_dir = root / args.dataset
    unit = f"fold{args.fold}" if prefold else f"seed{args.seed}"
    tag = f"{args.split}_{args.balance}_{args.variant}_{unit}"

    # ---- resume level 1: this cell is already finished -------------------
    if args.no_resume:
        cleanup_partial(out_dir, tag)
    elif is_complete(out_dir, tag):
        print(f"[resume] {args.dataset}/{tag} already complete - skipping. "
              f"Use --no-resume to force a rerun.")
        return

    # ---- data -----------------------------------------------------------
    X_drug, X_target, DTI = load_data(cfg, args, prefold)
    # keep the SMILES frame before the features overwrite it; it is the RDKit
    # fallback source for datasets that ship no fingerprint file
    smiles_frame = X_drug

    ser = cfg["datamodule"]["serializer"]
    feat_dir = DCGAT / ser["save_path"].lstrip("./")
    X_drug = torch.load(feat_dir / ser["drug_name"], weights_only=False)
    X_target = torch.load(feat_dir / ser["target_name"], weights_only=False)

    DTI = select_fold(DTI, args.fold if prefold else None)

    from utils import utils as dcgat_utils
    dataset = dcgat_utils.get_dataset(cfg, X_drug, X_target, DTI,
                                      ddi=None, skipped=None)

    warn_protocol_mismatch(out_dir, args.val_mode)

    val_note = rebuild_validation(dataset, args.split, args.val_mode,
                                  args.val_frac, args.seed)
    print(f"[val] {val_note}")

    dm = UNIDataModule(cfg, dataset, cfg["datamodule"]["dm_cfg"],
                       cfg["datamodule"]["splitting"],
                       cfg["datamodule"]["serializer"])

    # ---- model ----------------------------------------------------------
    model = Net(cfg, dataset, cfg["module"]["network"],
                cfg["module"]["optimizer"], cfg["module"]["criterion"],
                cfg["module"]["GAT_params"])

    # what the graph was actually built in, recorded in the result JSON so a
    # fallback can never be mistaken for the configured setting
    d_metric, metric_note = "l2", "n/a - batch-local graph (DCGAT construction)"

    # ---- split audit ----------------------------------------------------
    # A directory called `drug_coldstart` is not evidence that the split is
    # cold. Measured on the shipped folds, luo/drug_coldstart,
    # luo/protein_coldstart and yamanishi/protein_coldstart hold out no unseen
    # entity at all (see diag_splits.py), so a run against them produces warm
    # numbers under a cold label. This measures the property rather than
    # trusting the name, records it in the result JSON, and refuses to let a
    # mislabelled cell pass quietly.
    _tr, _te = dataset["train"], dataset["test"]
    _trd, _trp = set(_tr.iloc[:, 0].tolist()), set(_tr.iloc[:, 1].tolist())
    split_audit = {
        "test_pairs": int(len(_te)),
        "frac_unseen_drug": round(
            float(sum(1 for v in _te.iloc[:, 0] if v not in _trd) / max(len(_te), 1)), 4),
        "frac_unseen_target": round(
            float(sum(1 for v in _te.iloc[:, 1] if v not in _trp) / max(len(_te), 1)), 4),
    }
    _want = {"cold_drug": "frac_unseen_drug",
             "cold_target": "frac_unseen_target"}.get(args.split)
    split_audit["is_cold_as_labelled"] = (
        None if _want is None else bool(split_audit[_want] > 0.99))
    print(f"[split] test pairs={split_audit['test_pairs']} "
          f"unseen drugs={split_audit['frac_unseen_drug']:.1%} "
          f"unseen targets={split_audit['frac_unseen_target']:.1%}")
    if _want is not None and not split_audit["is_cold_as_labelled"]:
        print(f"[split] *** WARNING: --split {args.split} but only "
              f"{split_audit[_want]:.1%} of test pairs hold out an unseen "
              f"entity. This cell is NOT cold-start; do not report it as one. "
              f"The result JSON records this.")

    _ours = cfg["module"]["ours"]
    use_profiles = bool(_ours.get("profiles", False))
    hubness = _ours.get("hubness", "none")
    # the neighbour tables serve two consumers - the GAT's graph and the
    # interaction profiles - so they are built whenever either wants them
    if _ours["graph_mode"] == "global" or use_profiles:
        # Global kNN tables are built once per fold from the full embedding
        # matrices - not per batch. This is the whole point of module 1.
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        Xd = torch.tensor(dataset["X_drug"].values).float().to(dev)
        Xp = torch.tensor(dataset["X_target"].values).float().to(dev)
        t0 = time.time()
        knn_cache = HERE / "cache" / "knn"
        fit_drugs = torch.tensor(
            sorted(set(dataset["train"].iloc[:, 0].tolist())), device=dev)
        fit_prots = torch.tensor(
            sorted(set(dataset["train"].iloc[:, 1].tolist())), device=dev)
        # --- module 5: the drug graph's metric space --------------------
        # Measured on this repo's data, a drug's ChemBERTa nearest neighbours
        # share a known target 25-35% of the time against 30-41% for Morgan
        # Tanimoto, on both datasets and at every k tested. The features stay
        # ChemBERTa; only the neighbour choice moves.
        drug_metric = cfg["module"]["ours"].get("drug_metric", "embedding")
        Md, metric_note = Xd, "ChemBERTa L2 (no decoupling)"
        if drug_metric == "ecfp":
            from common.fingerprints import load_drug_metric
            got = load_drug_metric(args.dataset,
                                   [str(i) for i in dataset["X_drug"].index],
                                   DCGAT / "data", smiles_frame, device=dev)
            if got is None:
                # never silently fall back: the run JSON records what was used
                drug_metric = "embedding"
                metric_note = ("ECFP requested but unavailable (no shipped "
                               "fingerprints and no RDKit) - fell back to "
                               "ChemBERTa L2")
                print(f"[graph] WARNING: {metric_note}")
            else:
                Md, note = got
                metric_note = f"Morgan Tanimoto - {note}"
        d_metric = "tanimoto" if drug_metric == "ecfp" else "l2"

        # from the resolved config, not from args: a variant can carry its
        # own knn_k, and args.knn_k is None unless the flag was given
        knn_k = int(_ours["knn_k"])
        dg = GlobalKNNGraph.load_or_build(Md, fit_drugs, k=knn_k,
                                          cache_dir=knn_cache,
                                          metric=d_metric, hubness=hubness)
        pg = GlobalKNNGraph.load_or_build(Xp, fit_prots, k=knn_k,
                                          cache_dir=knn_cache, metric="l2",
                                          hubness=hubness)
        print(f"[graph] neighbour pool = training entities only "
              f"({fit_drugs.numel()} drugs, {fit_prots.numel()} proteins)")
        print(f"[graph] drug metric  : {metric_note}")
        print(f"[graph] protein metric: ESM-2 L2 (unchanged - measured to be "
              f"an adequate metric already)")
        print(f"[graph] hubness       : {hubness}")
        print(f"[graph] global kNN built in {time.time() - t0:.1f}s "
              f"(drugs={Xd.shape[0]}, proteins={Xp.shape[0]}, k={knn_k})")

        if _ours["graph_mode"] == "global":
            model.attach_global_graphs(dg, pg, Xd, Xp,
                                       X_drug_metric=Md, X_target_metric=Xp,
                                       drug_metric=d_metric, prot_metric="l2")

            if args.radius_init == "data":
                rd, rp = model.init_radii_from_data(Xd, Xp,
                                                    args.radius_percentile)
                print(f"[graph] radius initialised from data: drug={rd:.3f} "
                      f"protein={rp:.3f} (config said "
                      f"{cfg['module']['GAT_params']['drug_gat']['threshold']} / "
                      f"{cfg['module']['GAT_params']['prot_gat']['threshold']})")
            else:
                print("[graph] using the config thresholds verbatim - check "
                      "the degenerate-batch count in the result JSON")

        # --- module 7: neighbour interaction profiles -------------------
        if use_profiles:
            from common.graph import neighbour_weights
            from common.profiles import NeighbourProfiles, build_train_matrix
            Y = build_train_matrix(dataset["train"], Xd.size(0), Xp.size(0),
                                   device=dev)
            dw = neighbour_weights(Md, dg.neighbours, d_metric)
            pw = neighbour_weights(Xp, pg.neighbours, "l2")
            model.attach_profiles(NeighbourProfiles(Y, dg.neighbours, dw,
                                                    pg.neighbours, pw).to(dev))
            print(f"[profiles] training positives only: {int(Y.sum())} pairs "
                  f"over {Xd.size(0)}x{Xp.size(0)} "
                  f"({Y.numel() * 4 / 1e6:.0f} MB dense)")
            print(f"[profiles] cold-start pool dropout: "
                  f"{_ours.get('pool_dropout', 0.0)}")

    # ---- train ----------------------------------------------------------
    ckpt = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"), filename=tag,
        monitor="val_auc", mode="max", save_top_k=1,
        # save_last writes last_<tag>.ckpt every epoch; this is what makes
        # mid-run resume possible after a crash or disconnect
        save_last=True)
    ckpt.CHECKPOINT_NAME_LAST = f"last_{tag}"
    # patience and min_delta both mirror the baseline's callback config, so
    # that dcgat_repro stops where their published runs would have stopped
    early = EarlyStopping(monitor="val_auc", mode="max",
                          patience=args.patience, min_delta=args.min_delta)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        precision=args.precision if torch.cuda.is_available() else "32",
        max_epochs=cfg["trainer"]["max_epochs"],
        callbacks=[ckpt, early],
        default_root_dir=str(out_dir / "logs"),
        log_every_n_steps=10, enable_progress_bar=True)

    # ---- resume level 2: continue a partially trained run ----------------
    resume_from = None if args.no_resume else find_resume_checkpoint(out_dir, tag)
    if resume_from:
        print(f"[resume] continuing {tag} from {Path(resume_from).name} "
              f"(model + optimizer + epoch restored)")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    trainer.fit(model, dm, ckpt_path=resume_from)

    # threshold comes from validation, never from the test set it scores
    trainer.validate(model, dm, ckpt_path="best", verbose=False)
    val_thr, val_auprc, val_auroc = None, None, None
    if model.val_scores is not None:
        yv, sv = model.val_labels.numpy(), model.val_scores.numpy()
        val_thr = tune_threshold(yv, sv)
        # recorded so tune.py can select on validation and never touch test
        vm = evaluate_full(yv, sv, threshold=val_thr)
        val_auprc, val_auroc = vm["auprc"], vm["auroc"]

    trainer.test(model, dm, ckpt_path="best")
    elapsed = time.time() - t0

    # counted after fit: the GAT layers use in_channels=-1, so their weights
    # are LazyModule placeholders until the first forward pass and .numel()
    # raises on an UninitializedParameter before that
    def _count(only_trainable=False):
        total = 0
        for prm in model.parameters():
            if only_trainable and not prm.requires_grad:
                continue
            try:
                total += prm.numel()
            except (ValueError, RuntimeError):
                pass          # still uninitialized; nothing to count
        return total

    n_params, n_trainable = _count(), _count(True)

    # ---- dual-protocol evaluation ---------------------------------------
    y = model.test_labels.numpy()
    s = model.test_scores.numpy()
    metrics = evaluate_both(y, s, n_repeats=20, seed=args.seed,
                            threshold=val_thr)

    record = {
        "dataset": args.dataset, "split": args.split,
        "balance": args.balance, "variant": args.variant,
        "seed": args.seed, "fold": args.fold,
        "replication_unit": unit,
        # 2 epochs is a wiring check, not a result. Recorded so nothing
        # downstream can mistake one for the other: run_grid.ps1 re-runs a
        # dry-run cell instead of counting it done, and aggregate.py drops
        # these rows before building any table.
        "dry_run": bool(args.dry_run),
        "config": cfg["module"]["ours"],
        "hparams": {
            "batch_size": cfg["datamodule"]["dm_cfg"]["batch_size"],
            "lr": cfg["module"]["optimizer"]["lr"],
            "weight_decay": cfg["module"]["optimizer"]["weight_decay"],
            "mlp_layers": cfg["module"]["network"]["layers"],
            "drug_gat": cfg["module"]["GAT_params"]["drug_gat"],
            "prot_gat": cfg["module"]["GAT_params"]["prot_gat"],
            "best_params_file": bp_name,
        },
        "metrics": metrics,
        "train_seconds": round(elapsed, 1),
        "epochs_run": int(trainer.current_epoch),
        "best_epoch": (int(np.argmax(model.history["val_auc"]))
                       if model.history["val_auc"] else -1),
        "best_val_auc": (float(max(model.history["val_auc"]))
                         if model.history["val_auc"] else None),
        "history": model.history,
        "n_parameters": n_params,
        "n_trainable_parameters": n_trainable,
        # supports the "runs on a 12 GB 5070" claim with a measured number
        "peak_gpu_mem_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                            if torch.cuda.is_available() else None),
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else "cpu"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "torch_version": torch.__version__,
        "cns_sparsity": model.cross_gat.last_sparsity,
        "val_threshold": val_thr,
        "val_auprc": val_auprc,
        "val_auroc": val_auroc,
        "resumed": bool(resume_from),
        "degenerate_batches": model.degenerate_batches,
        "total_graph_batches": model.total_graph_batches,
        "radius_init": args.radius_init,
        "precision": args.precision,
        "patience": args.patience,
        "min_delta": args.min_delta,
        # effective, not requested: if ECFP was asked for and no fingerprint
        # source existed, this says 'l2' and the note says why
        "drug_graph_metric": d_metric,
        "drug_graph_metric_note": metric_note,
        "embed_dim": int(cfg["module"]["ours"].get("embed_dim", 0) or 0),
        "split_audit": split_audit,
        "val_mode": args.val_mode,
        "val_frac": args.val_frac,
        "val_note": val_note,
        "n_val": int(len(dataset["val"])),
        "n_train": int(len(dataset["train"])),
        # which test set this run actually scored. Replicates of one cell
        # must differ here; aggregate.py refuses a prefold cell whose folds
        # all share one fingerprint.
        "n_test": int(len(dataset["test"])),
        "test_set_hash": test_set_fingerprint(dataset),
        "profiles": bool(cfg["module"]["ours"].get("profiles", False)),
        "pool_dropout": float(cfg["module"]["ours"].get("pool_dropout", 0.0)),
        "hubness": cfg["module"]["ours"].get("hubness", "none"),
        "learned_radius": {
            "drug": float(model.drug_radius().detach().cpu()),
            "protein": float(model.prot_radius().detach().cpu())},
    }

    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    # raw predictions first, so the result JSON is only ever written once its
    # supporting artefacts exist; the JSON is what marks the run complete
    np.savez_compressed(res_dir / f"preds_{tag}.npz", y=y, s=s)
    atomic_write_json(res_dir / f"run_{tag}.json", record)
    cleanup_partial(out_dir, tag)   # run finished; drop the mid-run checkpoint

    full, bal = metrics["full"], metrics["balanced"]
    print(f"\n=== {args.dataset} / {tag} ===")
    print(f"  full     n={full['n']:6d} prior={full['prior']:.4f} "
          f"AUROC={full['auroc']:.4f} AUPRC={full['auprc']:.4f}")
    print(f"  balanced n={bal['n']:6d} prior=0.5000 "
          f"AUROC={bal['auroc']:.4f} AUPRC={bal['auprc']:.4f} "
          f"(+/-{bal['auprc_std']:.4f} over {bal['n_repeats']} draws)")
    print(f"  time={elapsed / 60:.1f} min  epochs={record['epochs_run']}  "
          f"params={n_params/1e6:.2f}M  cns_sparsity={record['cns_sparsity']}")
    if record["peak_gpu_mem_gb"] is not None:
        print(f"  peak GPU memory: {record['peak_gpu_mem_gb']:.2f} GB "
              f"on {record['gpu']}")
    print(f"  radius: drug={record['learned_radius']['drug']:.3f} "
          f"protein={record['learned_radius']['protein']:.3f}")
    if model.total_graph_batches and model.degenerate_batches:
        frac = model.degenerate_batches / model.total_graph_batches
        print(f"  WARNING: {frac:.1%} of batches had an empty graph "
              f"(self-loops only). The radius is mis-scaled for these "
              f"embeddings - the GAT was effectively an MLP. Re-run with "
              f"--radius-init data, or raise --radius-percentile.")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
