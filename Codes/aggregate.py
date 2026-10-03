"""Build the paper's results tables from the per-run JSON files.

Reads <dataset>/results/run_*.json, collapses seeds into mean +/- std, runs the
paired significance tests against the DCGAT reproduction, and writes:

  tables/main_<protocol>.csv     one row per (dataset, split, balance, variant)
  tables/metrics_<protocol>.csv  the same cells with every saved metric -
                                 AUROC, AUPRC, F1, precision, recall,
                                 specificity, balanced accuracy, accuracy,
                                 MCC - for comparing against papers that
                                 quote a different subset
  tables/significance.csv        ours vs dcgat_repro, per cell
  tables/ablation.csv            per-module deltas off the full model
  tables/summary.md              markdown version for pasting into the draft

Every table carries the positive prior, because AUPRC without its prior is
not interpretable and not comparable across protocols.

Usage:
  python aggregate.py                      # all datasets, both protocols
  python aggregate.py --protocol balanced  # just the balanced protocol
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common.stats import (aggregate, build_table, compare_variants,
                          format_cell, load_runs)

HERE = Path(__file__).resolve().parent
DATASETS = ["bindingdb", "drugbank", "yamanishi", "luo"]
SPLITS = ["random", "cold_drug", "cold_target"]
BALANCES = ["balanced", "unbalanced"]
ABLATIONS = ["no_globalgraph", "no_cns", "no_hardneg", "no_contrastive",
             "cns_soft", "no_ecfp", "with_proj", "no_profiles",
             "no_ecfp_profiles", "with_coldsim", "no_csls"]

# Every metric train.py already saves. DTI papers quote different subsets -
# DCGAT reports AUC/AUPR/F1, others add accuracy, MCC or recall - so all of
# them are written out and the comparison table is assembled from the columns
# a given paper happens to use. Nothing here needs a rerun: the runs carry
# these already.
#
# AUROC and AUPRC stay the headline metrics because they are threshold-free.
# Everything after `auprc` in this list depends on the operating threshold,
# which train.py picks on VALIDATION data; a threshold fitted on test inflates
# F1 by fitting one free parameter to the data being scored, and each run
# records `threshold_source` so a reader can tell which happened.
METRICS = ["auroc", "auprc", "f1", "precision", "recall", "specificity",
           "balanced_accuracy", "accuracy", "mcc"]


def collect():
    runs = []
    for d in DATASETS:
        runs.extend(load_runs(HERE.parent / "Results" / d / "results"))
    dry = [r for r in runs if r.get("dry_run")]
    if dry:
        print(f"Ignoring {len(dry)} dry-run result(s): 2 epochs is a wiring "
              f"check, not a measurement.")
        runs = [r for r in runs if not r.get("dry_run")]
    return drop_collapsed_replicates(runs)


def _test_identity(r):
    """What identifies the test set a run scored.

    Runs written after the fold-selection fix carry `test_set_hash`. Older
    runs do not, so fall back to (test size, prior) - which differs between
    genuine Yamanishi/Luo folds (3,305-3,994 pairs, priors 0.073-0.106 on
    Yamanishi cold-drug), so identical values across ten folds is not chance.
    """
    if r.get("test_set_hash"):
        return r["test_set_hash"]
    m = r["metrics"]["full"]
    return (m.get("n"), round(float(m.get("prior", 0)), 6))


def drop_collapsed_replicates(runs):
    """Exclude cells whose replicates all scored the same test set.

    Until the fold-selection fix, every Yamanishi and Luo run used fold 1
    regardless of --fold, so a cell reported as ten folds was one split
    replicated ten times. Those runs are real measurements of fold 1, but a
    table would present them as a ten-fold estimate - so they are dropped
    here, loudly, rather than aggregated.
    """
    cells = {}
    for r in runs:
        key = (r["dataset"], r["split"], r["balance"], r["variant"])
        cells.setdefault(key, []).append(r)
    bad = {k for k, rs in cells.items()
           if len(rs) > 1 and len({_test_identity(r) for r in rs}) == 1}
    if bad:
        by_ds = {}
        for k in bad:
            by_ds[k[0]] = by_ds.get(k[0], 0) + len(cells[k])
        print(f"EXCLUDED {sum(by_ds.values())} run(s) in {len(bad)} cell(s) "
              f"whose replicates all scored ONE test set "
              f"({', '.join(f'{d}: {n}' for d, n in sorted(by_ds.items()))}).")
        print("  These predate the fold-selection fix: every fold was fold 1. "
              "Delete and re-run them; see run.txt.")
    return [r for r in runs
            if (r["dataset"], r["split"], r["balance"], r["variant"]) not in bad]


def check_protocol(runs):
    """Refuse to average across validation protocols.

    `--val-mode inherit` keeps the baseline's own validation set, so ours and
    dcgat_repro differ in the model and nothing else. `--val-mode cold`
    re-derives a validation split matching the test condition. Both are
    defensible; a table built from a mixture of the two is not, because the
    difference between two rows is then partly the model and partly the
    protocol. Every result JSON records which was used.
    """
    modes = {}
    for r in runs:
        modes.setdefault(r.get("val_mode", "unknown"), []).append(r)
    if len(modes) > 1:
        counts = ", ".join(f"{m}: {len(v)}" for m, v in sorted(modes.items()))
        raise SystemExit(
            f"Results mix validation protocols ({counts}). "
            "Tables built from a mixture are not interpretable. Keep one "
            "protocol per results directory: move or delete the minority "
            "runs, or re-run them with the matching --val-mode.")
    return next(iter(modes), "unknown")


def mean_prior(runs, key, protocol):
    vals = [r["metrics"][protocol]["prior"] for r in runs
            if (r["dataset"], r["split"], r["balance"]) == key]
    return float(np.mean(vals)) if vals else float("nan")


def coldness(runs, key):
    """What a cell's split MEASURABLY is, from the per-run audit.

    Three of the shipped cold-start fold directories hold out no unseen entity
    (see diag_splits.py), so `split == "cold_drug"` is not sufficient evidence
    that a row is a cold-start result. train.py measures the property per run
    and stores it as `split_audit`; this carries it into every table so a warm
    row cannot be read as a cold one.

    Returns "warm", "cold", "MISLABELLED-warm", or "unknown" for runs written
    before the audit existed.
    """
    sub = [r for r in runs
           if (r["dataset"], r["split"], r["balance"]) == key]
    if not sub:
        return "unknown"
    audits = [r.get("split_audit") for r in sub]
    if any(a is None for a in audits):
        return "unknown"
    if sub[0]["split"] == "random":
        return "warm"
    flags = {bool(a.get("is_cold_as_labelled")) for a in audits}
    if flags == {True}:
        return "cold"
    if flags == {False}:
        return "MISLABELLED-warm"
    return "mixed"


def unseen_frac(runs, key):
    sub = [r for r in runs
           if (r["dataset"], r["split"], r["balance"]) == key
           and r.get("split_audit")]
    if not sub:
        return float("nan")
    field = ("frac_unseen_target" if sub[0]["split"] == "cold_target"
             else "frac_unseen_drug")
    return float(np.mean([r["split_audit"][field] for r in sub]))


def write_main(runs, protocol, out_dir):
    rows = []
    for metric in ("auroc", "auprc"):
        table = build_table(runs, protocol=protocol, metric=metric)
        for (ds, split, bal, variant), agg in sorted(table.items()):
            key = (ds, split, bal)
            rows.append({
                "dataset": ds, "split": split, "balance": bal,
                # what the split measurably is, not what its directory is called
                "split_measured": coldness(runs, key),
                "frac_unseen": round(unseen_frac(runs, key), 4),
                "variant": variant, "protocol": protocol, "metric": metric,
                "mean": round(agg["mean"], 4), "std": round(agg["std"], 4),
                "n_seeds": agg["n"],
                "prior": round(mean_prior(runs, key, protocol), 4),
                "cell": format_cell(agg),
            })
    path = out_dir / f"main_{protocol}.csv"
    _write_csv(path, rows)
    return rows


def write_all_metrics(runs, protocol, out_dir):
    """One row per cell and variant, one column per metric.

    This is the table a comparison against published work is built from: find
    the metrics the other paper quotes, take those columns, and state the
    prior and protocol next to them.
    """
    tables = {m: build_table(runs, protocol=protocol, metric=m)
              for m in METRICS}
    keys = sorted({k for t in tables.values() for k in t})
    rows = []
    for (ds, split, bal, variant) in keys:
        key = (ds, split, bal)
        row = {
            "dataset": ds, "split": split, "balance": bal,
            "split_measured": coldness(runs, key),
            "variant": variant, "protocol": protocol,
            "prior": round(mean_prior(runs, key, protocol), 4),
        }
        for m in METRICS:
            agg = tables[m].get((ds, split, bal, variant))
            row[m] = format_cell(agg) if agg and agg["n"] else "-"
            row[f"{m}_mean"] = round(agg["mean"], 4) if agg and agg["n"] else ""
        row["n_replicates"] = (tables["auroc"].get((ds, split, bal, variant))
                               or {}).get("n", 0)
        # a threshold fitted on test inflates every metric after auprc
        srcs = {r["metrics"][protocol].get("threshold_source")
                for r in runs
                if (r["dataset"], r["split"], r["balance"], r["variant"])
                == (ds, split, bal, variant)
                and protocol in r.get("metrics", {})}
        row["threshold_source"] = "/".join(sorted(x for x in srcs if x))
        rows.append(row)
    _write_csv(out_dir / f"metrics_{protocol}.csv", rows)
    return rows


def write_significance(runs, protocol, out_dir):
    rows = []
    for metric in ("auroc", "auprc"):
        cmp = compare_variants(runs, ours="full", baseline="dcgat_repro",
                               protocol=protocol, metric=metric)
        for (ds, split, bal), st in sorted(cmp.items()):
            rows.append({
                "dataset": ds, "split": split, "balance": bal,
                "split_measured": coldness(runs, (ds, split, bal)),
                "protocol": protocol, "metric": metric,
                "n_pairs": st["n_pairs"],
                "mean_delta": round(st["mean_delta"], 4),
                "wilcoxon_p": round(st["wilcoxon_p"], 4),
                "ttest_p": round(st["ttest_p"], 4),
                "cohens_d": round(st["cohens_d"], 3),
                "significant_05": bool(st["wilcoxon_p"] < 0.05),
            })
    _write_csv(out_dir / f"significance_{protocol}.csv", rows)
    return rows


def write_ablation(runs, protocol, out_dir, metric="auprc"):
    """Delta of each single-module ablation relative to the full model."""
    rows = []
    for ablation in ABLATIONS:
        cmp = compare_variants(runs, ours="full", baseline=ablation,
                               protocol=protocol, metric=metric)
        for (ds, split, bal), st in sorted(cmp.items()):
            rows.append({
                "dataset": ds, "split": split, "balance": bal,
                "split_measured": coldness(runs, (ds, split, bal)),
                "removed": ablation, "protocol": protocol, "metric": metric,
                "delta_from_full": round(st["mean_delta"], 4),
                "n_pairs": st["n_pairs"],
                "wilcoxon_p": round(st["wilcoxon_p"], 4),
                # Wilcoxon cannot go below 0.0625 at n=5, so on the seed
                # datasets it reports "not significant" whatever the data do.
                # The paired t-test is the gate report.py uses; carry it here
                # so the ablation table and the headline table agree.
                "ttest_p": round(st["ttest_p"], 4),
            })
    _write_csv(out_dir / f"ablation_{protocol}.csv", rows)
    return rows


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        print(f"  {path.name}: no rows")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  {path.name}: {len(rows)} rows")


def write_summary(runs, out_dir):
    """Markdown headline table: cold-start AUPRC, ours vs baseline."""
    lines = ["# Results summary", "",
             "AUPRC, mean +/- std over seeds. Prior stated per row because",
             "AUPRC is not comparable across different class balances.", "",
             "`setting` is the split as **measured**, not as its directory is",
             "named: three of the shipped cold-start fold sets hold out no",
             "unseen entity (`python diag_splits.py`). Rows marked",
             "MISLABELLED-warm are warm-start results and must never be",
             "reported as cold start.", ""]
    for protocol in ("full", "balanced"):
        table = build_table(runs, protocol=protocol, metric="auprc")
        lines += [f"## Protocol: {protocol}", "",
                  "| dataset | split | setting | unseen | balance | prior | "
                  "DCGAT (repro) | ours | delta |",
                  "|---|---|---|---|---|---|---|---|---|"]
        flagged = False
        for ds in DATASETS:
            for split in SPLITS:
                for bal in BALANCES:
                    key = (ds, split, bal)
                    base = table.get((ds, split, bal, "dcgat_repro"))
                    ours = table.get((ds, split, bal, "full"))
                    if not base and not ours:
                        continue
                    prior = mean_prior(runs, key, protocol)
                    cold = coldness(runs, key)
                    uf = unseen_frac(runs, key)
                    if cold == "MISLABELLED-warm":
                        flagged = True
                    d = ("%+.3f" % (ours["mean"] - base["mean"])
                         if base and ours and base["n"] and ours["n"] else "-")
                    lines.append(
                        f"| {ds} | {split} | {cold} | "
                        f"{'-' if np.isnan(uf) else format(uf, '.0%')} | "
                        f"{bal} | {prior:.3f} | "
                        f"{format_cell(base) if base else '-'} | "
                        f"{format_cell(ours) if ours else '-'} | {d} |")
        if flagged:
            lines += ["", "> **Warning.** Rows marked `MISLABELLED-warm` come "
                          "from directories named for cold start whose test "
                          "entities all appear in training. They are warm-start "
                          "results. Reproducing DCGAT's published figures on "
                          "them is evidence for the split finding, not a "
                          "cold-start comparison."]
        lines.append("")
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines))
    print(f"  summary.md: {len(lines)} lines")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["full", "balanced", "both"],
                    default="both")
    args = ap.parse_args()

    runs = collect()
    if not runs:
        raise SystemExit("No run_*.json found. Train something first.")
    mode = check_protocol(runs)
    print(f"Loaded {len(runs)} runs "
          f"({len({r['seed'] for r in runs})} distinct seeds), "
          f"validation protocol: {mode}")

    out_dir = HERE.parent / "Tables"
    out_dir.mkdir(exist_ok=True)

    protocols = ["full", "balanced"] if args.protocol == "both" else [args.protocol]
    for p in protocols:
        print(f"\nProtocol: {p}")
        write_main(runs, p, out_dir)
        write_all_metrics(runs, p, out_dir)
        write_significance(runs, p, out_dir)
        write_ablation(runs, p, out_dir)
    write_summary(runs, out_dir)
    print(f"\nTables written to {out_dir}")


if __name__ == "__main__":
    main()

