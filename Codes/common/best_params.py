"""DCGAT's tuned hyperparameters, applied safely.

DCGAT ships Optuna-tuned settings in `configs/best_params/*.yaml`, keyed by
literal Python assignment strings:

    cfg['datamodule']['dm_cfg']['batch_size']: 512
    cfg['module']['optimizer']['lr']: 0.0003812893838038673

and applies them with `exec(f"{key} = {value}")` (utils/utils.py:304). That
works - item assignment mutates the dict in place - but it executes arbitrary
strings from a config file. This module parses the key path and assigns
directly instead.

WHY THIS MATTERS FOR THE COMPARISON.
Reproducing DCGAT with hyperparameters they never used would make
`dcgat_repro` a strawman and invalidate every delta in the paper. Their tuned
settings differ from the module defaults in ways that matter a lot:

    setting                 batch   lr        MLP layers      drug GAT
    luo_GAT                   512   3.81e-4   [256,128,64]    96 x 8 heads
    yamanishi_GAT            1280   3.81e-4   [256,128,64]    96 x 8 heads
    random_balanced_GAT       512   2.46e-4   [512,256]      256 x 8 heads
    cold_drug_balanced_GAT    128   1.85e-4   [256,128]       64 x 2 heads

Batch size ranges over a factor of ten. That matters twice over here: it sets
how many negatives the contrastive loss sees, and under DCGAT's batch-local
graph it also sets the graph size.

WHICH FILE GOES WITH WHICH DATASET.
Taken from the `best_param_name` field of each of their training configs, so
we run what they ran:

    bindingDB_train_GAT.yaml -> random_balanced_GAT.yaml
    drugbank_train_GAT.yaml  -> cold_drug_balanced_GAT.yaml
    yamanishi_train.yaml     -> yamanishi_GAT.yaml
    luo_train.yaml           -> luo.yaml          (no GAT block at all)

Note two quirks of their setup, preserved here so the baseline is faithful:
  * the file is fixed per *dataset*, not per split - running BindingDB
    cold-start still uses `random_balanced_GAT.yaml`;
  * `luo.yaml` is the MLP parameter set and carries no GAT block, so Luo runs
    on the module defaults for everything GAT-related.

`cold_drug_balanced_GAT.yaml` is also the only file that tunes the similarity
thresholds, and Optuna chose 0.021 (drug) and 0.011 (protein). Against raw
ChemBERTa distances - median 12.08 on BindingDB - those admit no edges at all.
Their own search drove the graph towards empty.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

# dataset -> the best_params file their own training config points at
DATASET_BEST_PARAMS = {
    "bindingdb": "random_balanced_GAT.yaml",
    "drugbank": "cold_drug_balanced_GAT.yaml",
    "yamanishi": "yamanishi_GAT.yaml",
    "luo": "luo.yaml",
}

_KEY_RE = re.compile(r"^cfg((?:\['[^']+'\])+)$")
_PART_RE = re.compile(r"\['([^']+)'\]")


def parse_key(key: str):
    """'cfg['a']['b']' -> ['a', 'b']; None if the key is not that shape."""
    m = _KEY_RE.match(key.strip())
    if not m:
        return None
    return _PART_RE.findall(m.group(1))


def parse_value(value):
    """Their values are Python literals, sometimes double-quoted ("'ReLU'")."""
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value.strip())
    except (ValueError, SyntaxError):
        return value


def apply_best_params(cfg: dict, path: Path, verbose: bool = True) -> dict:
    """Overlay one best_params file onto cfg, in place. Returns cfg."""
    import yaml

    path = Path(path)
    if not path.exists():
        if verbose:
            print(f"[best_params] {path} not found - using config defaults")
        return cfg

    with open(path) as f:
        params = yaml.safe_load(f) or {}

    applied, skipped = [], []
    for key, raw in params.items():
        parts = parse_key(key)
        if not parts:
            skipped.append(key)
            continue
        node = cfg
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = parse_value(raw)
        applied.append((".".join(parts), node[parts[-1]]))

    if verbose:
        print(f"[best_params] {path.name}: applied {len(applied)} overrides")
        for k, v in applied:
            print(f"    {k} = {v}")
        if skipped:
            print(f"    (skipped unparseable keys: {skipped})")
    return cfg


def resolve(dataset: str, dcgat_root: Path, override: str | None = None):
    """Path to the best_params file for a dataset, or None to skip."""
    if override in ("none", "None"):
        return None
    name = override or DATASET_BEST_PARAMS.get(dataset)
    if not name:
        return None
    return Path(dcgat_root) / "configs" / "best_params" / name
