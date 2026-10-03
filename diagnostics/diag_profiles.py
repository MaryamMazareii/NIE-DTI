"""Leakage audit and predictive check for the neighbour interaction profiles.

Two things have to be true before this feature can go in a paper:

  1. NO LEAKAGE. The profile must be computable from training labels alone.
     Checked three ways: no test/val pair appears in Y_train, every neighbour
     is drawn from the training pool, and the pair being scored is never its
     own evidence.

  2. IT MUST CARRY SIGNAL. Scored as a standalone predictor on the test split,
     against the prior as the random floor. This is what says whether module 7
     is worth the two dimensions - measured before any GPU time is spent on it.

Run: python diag_profiles.py [--dataset luo] [--split cold_drug]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DCGAT = HERE.parent / "DCGAT-DTI"
sys.path.insert(0, str(DCGAT))
sys.path.insert(0, str(HERE))
from common.compat import install_numpy2_unpickle_shim  # noqa: E402

install_numpy2_unpickle_shim()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="luo")
    ap.add_argument("--split", default="cold_drug")
    ap.add_argument("--balance", default="balanced")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--knn-k", type=int, default=10)
    args = ap.parse_args()

    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    import train as T
    from common.dataloader import UNIDataModule
    from common.fingerprints import load_drug_metric
    from common.graph import GlobalKNNGraph, neighbour_weights
    from common.profiles import NeighbourProfiles, build_train_matrix

    class A:
        pass
    a = A()
    a.__dict__.update(dict(dataset=args.dataset, split=args.split,
                           balance=args.balance, fold=args.fold, seed=0,
                           variant="full", batch_size=None, num_workers=0,
                           max_epochs=2, dry_run=True, best_params=None,
                           knn_k=args.knn_k, max_degree=32, beta=1.0,
                           lambda_ct=1.0, cns_top_k=16, drug_metric=None,
                           embed_dim=None, pool_dropout=None, hubness=None))
    cfg, prefold = T.build_cfg(a)
    X_drug, X_target, DTI = T.load_data(cfg, a, prefold)
    smiles = X_drug
    ser = cfg["datamodule"]["serializer"]
    fd = DCGAT / ser["save_path"].lstrip("./")
    X_drug = torch.load(fd / ser["drug_name"], weights_only=False)
    X_target = torch.load(fd / ser["target_name"], weights_only=False)
    from train import select_fold
    DTI = select_fold(DTI, args.fold)

    from utils import utils as dcgat_utils
    ds = dcgat_utils.get_dataset(cfg, X_drug, X_target, DTI, ddi=None,
                                 skipped=None)
    dm = UNIDataModule(cfg, ds, cfg["datamodule"]["dm_cfg"],
                       cfg["datamodule"]["splitting"],
                       cfg["datamodule"]["serializer"])
    dm.setup()

    Xd = torch.tensor(ds["X_drug"].values).float()
    Xp = torch.tensor(ds["X_target"].values).float()
    train_df = ds["train"]
    fit_d = torch.tensor(sorted(set(train_df.iloc[:, 0].tolist())))
    fit_p = torch.tensor(sorted(set(train_df.iloc[:, 1].tolist())))

    got = load_drug_metric(args.dataset, [str(i) for i in ds["X_drug"].index],
                           DCGAT / "data", smiles)
    Md, dmetric = (got[0], "tanimoto") if got else (Xd, "l2")

    dg = GlobalKNNGraph(Md, fit_d, k=args.knn_k, metric=dmetric,
                        hubness="csls")
    pg = GlobalKNNGraph(Xp, fit_p, k=args.knn_k, metric="l2", hubness="csls")
    Y = build_train_matrix(train_df, Xd.size(0), Xp.size(0))
    prof = NeighbourProfiles(Y, dg.neighbours,
                             neighbour_weights(Md, dg.neighbours, dmetric),
                             pg.neighbours,
                             neighbour_weights(Xp, pg.neighbours, "l2"))

    test_df = ds["test"]
    td = torch.tensor(test_df.iloc[:, 0].to_numpy(), dtype=torch.long)
    tt = torch.tensor(test_df.iloc[:, 1].to_numpy(), dtype=torch.long)
    ty = torch.tensor(test_df.iloc[:, 2].to_numpy(), dtype=torch.float)

    print("=" * 70)
    print(f"LEAKAGE AUDIT - {args.dataset}/{args.split}/{args.balance} "
          f"fold {args.fold}")
    print("=" * 70)
    n_pos_test_in_Y = int(Y[td, tt][ty > 0].sum())
    print(f"  train positives in Y            : {int(Y.sum())}")
    print(f"  TEST positives present in Y     : {n_pos_test_in_Y}  "
          f"{'<-- LEAK' if n_pos_test_in_Y else 'OK'}")
    pool_ok = bool(torch.isin(dg.neighbours, fit_d).all()
                   and torch.isin(pg.neighbours, fit_p).all())
    print(f"  all neighbours in training pool : {pool_ok}  "
          f"{'OK' if pool_ok else '<-- LEAK'}")
    self_ok = not bool((dg.neighbours ==
                        torch.arange(dg.neighbours.size(0)).unsqueeze(1)).any())
    print(f"  no entity is its own neighbour  : {self_ok}  "
          f"{'OK' if self_ok else '<-- LEAK'}")
    if args.split == "cold_drug":
        unseen = ~torch.isin(td, fit_d)
        print(f"  test drugs unseen in training   : "
              f"{int(unseen.sum())}/{len(td)} "
              f"({'cold split confirmed' if unseen.any() else 'NOT COLD'})")

    print()
    print("=" * 70)
    print("PREDICTIVE CHECK - profile features alone, on the test split")
    print("=" * 70)
    with torch.no_grad():
        f = prof(td, tt)
    yv = ty.numpy()
    prior = float(yv.mean())
    print(f"  test pairs {len(yv)}, positives {int(yv.sum())}, "
          f"prior {prior:.4f}  (= random-classifier AUPRC)")
    for name, col in (("s_drug (neighbour drugs -> this target)", 0),
                      ("s_prot (this drug -> neighbour targets)", 1)):
        v = f[:, col].numpy()
        if v.std() == 0:
            print(f"  {name:<42} constant, no signal")
            continue
        print(f"  {name:<42} AUPRC={average_precision_score(yv, v):.4f}  "
              f"AUROC={roc_auc_score(yv, v):.4f}  "
              f"nonzero={float((v > 0).mean()):.1%}")
    both = f.sum(1).numpy()
    print(f"  {'s_drug + s_prot':<42} AUPRC="
          f"{average_precision_score(yv, both):.4f}  "
          f"AUROC={roc_auc_score(yv, both):.4f}")


if __name__ == "__main__":
    main()
