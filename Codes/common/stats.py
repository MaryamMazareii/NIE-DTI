"""Seed-level aggregation and significance testing.

Cold-start AUPRC is noisy: at ~0.50 the fold-to-fold standard deviation is
easily 0.03-0.05, so a +0.03 mean difference can be indistinguishable from
run-to-run variation. A single-seed improvement is not evidence.

Every reported cell therefore comes from >= 5 seeds, and every claim of
improvement over the DCGAT baseline is backed by a paired test over matched
seeds (Wilcoxon signed-rank, with a paired t-test reported alongside since
5 seeds is near the floor of what Wilcoxon can resolve - at n=5 its smallest
attainable two-sided p is 0.0625, so it can never reach p<0.05 on its own).

Run more seeds if a result matters and sits near the boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    from scipy import stats as _scipy_stats
except ImportError:  # scipy is optional; tests degrade to NaN without it
    _scipy_stats = None


def aggregate(values):
    """mean / std / n for one cell of the results table."""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)],
                   dtype=float)
    if v.size == 0:
        return {"mean": float('nan'), "std": float('nan'), "n": 0}
    return {"mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size)}


def paired_test(ours, baseline):
    """Paired comparison of matched seeds.

    ours / baseline : sequences of per-seed metric values, same seeds in the
                      same order.

    Wilcoxon signed-rank is the primary test (no normality assumption); the
    paired t-test is reported because at n=5 Wilcoxon cannot produce p<0.05.
    """
    a = np.asarray(ours, dtype=float)
    b = np.asarray(baseline, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]

    out = {
        "n_pairs": int(a.size),
        "mean_delta": float((a - b).mean()) if a.size else float('nan'),
        "wilcoxon_p": float('nan'),
        "ttest_p": float('nan'),
        "cohens_d": float('nan'),
    }
    if a.size < 2 or _scipy_stats is None:
        return out
    if np.allclose(a, b):
        out["wilcoxon_p"] = 1.0
        out["ttest_p"] = 1.0
        out["cohens_d"] = 0.0
        return out

    try:
        out["wilcoxon_p"] = float(
            _scipy_stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        pass
    out["ttest_p"] = float(_scipy_stats.ttest_rel(a, b).pvalue)

    diff = a - b
    sd = diff.std(ddof=1)
    out["cohens_d"] = float(diff.mean() / sd) if sd > 0 else float('inf')
    return out


def load_runs(results_dir, pattern="run_*.json"):
    """Load every per-run JSON written by train.py under results_dir."""
    runs = []
    for p in sorted(Path(results_dir).glob(pattern)):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def build_table(runs, protocol="full", metric="auprc"):
    """Collapse runs into {(dataset, split, balance, variant): aggregate}.

    Each run JSON is expected to carry `dataset`, `split`, `balance`,
    `variant`, `seed`, and `metrics[protocol][metric]`.
    """
    cells = {}
    for r in runs:
        key = (r["dataset"], r["split"], r["balance"], r["variant"])
        val = r.get("metrics", {}).get(protocol, {}).get(metric)
        cells.setdefault(key, []).append(val)
    return {k: aggregate(v) for k, v in cells.items()}


def replication_unit(run):
    """What one replicate IS for this run - a seed, or a precomputed fold.

    BindingDB and DrugBank replicate over seeds 0..4. Yamanishi and Luo
    replicate over the ten precomputed folds, and every one of those runs
    carries the same `seed` (the default), so pairing on `seed` collapses all
    ten folds onto one key and silently keeps whichever loaded last. train.py
    records the unit explicitly; this reads it, and reconstructs it for runs
    written before it did.
    """
    unit = run.get("replication_unit")
    if unit:
        return unit
    if run.get("fold") is not None:
        return f"fold{run['fold']}"
    return f"seed{run.get('seed')}"


def compare_variants(runs, ours="full", baseline="dcgat_repro",
                     protocol="full", metric="auprc"):
    """Paired ours-vs-baseline test per (dataset, split, balance) cell.

    Replicates are matched explicitly by replication unit, so a missing run on
    one side drops that pair rather than silently shifting the alignment.
    """
    by_key = {}
    for r in runs:
        key = (r["dataset"], r["split"], r["balance"])
        val = r.get("metrics", {}).get(protocol, {}).get(metric)
        (by_key.setdefault(key, {}).setdefault(r["variant"], {})
         [replication_unit(r)]) = val

    results = {}
    for key, variants in by_key.items():
        a_map = variants.get(ours, {})
        b_map = variants.get(baseline, {})
        units = sorted(set(a_map) & set(b_map))
        if not units:
            continue
        results[key] = paired_test([a_map[u] for u in units],
                                   [b_map[u] for u in units])
        results[key]["units"] = units
    return results


def format_cell(agg, decimals=3):
    """'0.612 +/- 0.021' for the results table."""
    if agg["n"] == 0:
        return "-"
    return f"{agg['mean']:.{decimals}f} +/- {agg['std']:.{decimals}f}"
