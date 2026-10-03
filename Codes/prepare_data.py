"""One-time preprocessing cache.

DCGAT's PREPROCESS re-parses the raw source files on every run. For BindingDB
that means re-reading `BindingDB_All_202406.tsv` - 6.1 GB - once per training
run. Across the ~360-run experiment grid that is the single largest cost in
the whole project, and it is entirely redundant: the parse is deterministic
and its output is a few MB.

This script runs each dataset's preprocessing once and pickles the resulting
(X_drug, X_target, DTI) frames into v_14/cache/. train.py loads the cache when
present. Once bindingdb is cached, the 6.1 GB TSV can be deleted or moved off
the system drive - which matters here, because extracting data.zip left the C:
drive nearly full.

Usage:
  python prepare_data.py                      # all four
  python prepare_data.py --dataset bindingdb  # just one
  python prepare_data.py --force              # rebuild existing caches
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

# must run before any torch.load of the shipped feature files
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.compat import install_numpy2_unpickle_shim, stub_optional_imports
install_numpy2_unpickle_shim()
stub_optional_imports()

HERE = Path(__file__).resolve().parent
DCGAT = HERE.parent / "DCGAT-DTI"
sys.path.insert(0, str(DCGAT))
sys.path.insert(0, str(HERE))

CACHE = HERE.parent / "cache"
DATASETS = ["bindingdb", "drugbank", "yamanishi", "luo"]


def cache_path(dataset: str, variant: str = "base") -> Path:
    return CACHE / f"{dataset}__{variant}.pkl"


def load_config(dataset: str):
    import yaml
    with open(HERE.parent / "Results" / dataset / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


def resolve_fold(cfg, split: str, balance: str, fold: int):
    """Point a prefold config at one specific (setting, fold) pair."""
    key = f"{split}|{balance}"
    fold_dir = cfg["fold_dirs"][key]
    cfg["preprocess"]["data_path"] = fold_dir
    cfg["preprocess"]["data_name"] = [f"train_fold_{fold}.csv",
                                      f"test_fold_{fold}.csv"]
    return cfg


def build(dataset: str, split: str = None, balance: str = None,
          fold: int = None, force: bool = False):
    """Run PREPROCESS for one dataset (and fold, if prefold) and cache it."""
    from utils.preprocess import PREPROCESS

    cfg = load_config(dataset)
    if cfg.get("split_mode") == "prefold":
        assert split and balance and fold, \
            f"{dataset} is prefold - pass split, balance and fold"
        cfg = resolve_fold(cfg, split, balance, fold)
        variant = f"{split}_{balance}_fold{fold}"
    else:
        variant = "base"

    path = cache_path(dataset, variant)
    if path.exists() and not force:
        print(f"  {dataset}/{variant}: cached already ({path.stat().st_size/1e6:.1f} MB)")
        return path

    # PREPROCESS reads paths relative to the DCGAT repo root
    import os
    cwd = os.getcwd()
    os.chdir(DCGAT)
    try:
        t0 = time.time()
        X_drug, X_target, DTI = PREPROCESS(cfg["preprocess"]).process_data()
        dt = time.time() - t0
    finally:
        os.chdir(cwd)

    CACHE.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"X_drug": X_drug, "X_target": X_target, "DTI": DTI}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)

    n_dti = len(DTI[0]) if isinstance(DTI, dict) else len(DTI)
    print(f"  {dataset}/{variant}: {len(X_drug)} drugs, {len(X_target)} targets, "
          f"{n_dti} pairs | parsed in {dt:.0f}s | cache {path.stat().st_size/1e6:.1f} MB")
    return path


def load(dataset: str, variant: str = "base"):
    """Load a cached preprocessing result, or None if absent."""
    path = cache_path(dataset, variant)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--folds", type=int, default=10,
                    help="how many folds to cache for prefold datasets")
    args = ap.parse_args()

    targets = [args.dataset] if args.dataset else DATASETS
    for ds in targets:
        print(f"\n=== {ds} ===")
        cfg = load_config(ds)
        if cfg.get("split_mode") == "prefold":
            seen = set()
            for split in ["random", "cold_drug", "cold_target"]:
                for balance in ["balanced", "unbalanced"]:
                    d = cfg["fold_dirs"][f"{split}|{balance}"]
                    if d in seen:
                        continue          # cold dirs are shared across balance
                    seen.add(d)
                    for fold in range(1, args.folds + 1):
                        build(ds, split, balance, fold, force=args.force)
        else:
            build(ds, force=args.force)

    print(f"\nCaches in {CACHE}")
    if (DCGAT / "data" / "bindingDB" / "BindingDB_All_202406.tsv").exists():
        print("\nOnce bindingdb is cached you can reclaim ~6.1 GB:")
        print("  rm \"" + str(DCGAT / "data/bindingDB/BindingDB_All_202406.tsv") + "\"")


if __name__ == "__main__":
    main()
