"""One readout of where the model actually stands, warm start and cold start.

aggregate.py writes the machine-readable tables; this reads the same runs and
answers the question a reviewer asks first - on how many cells is the model
better, on which metric, and is the difference bigger than the noise.

Two things it refuses to hide:

  * AUROC and AUPRC are reported side by side. A method can move one and not
    the other, and reporting only the flattering one is how papers get
    retracted. Where they disagree, the disagreement is the finding.
  * Warm start and cold start are separate sections, and a cell is filed by
    what its split MEASURABLY is (train.py's per-run audit), not by the name
    of its directory. Three of the shipped "cold start" fold sets hold out no
    unseen entity; their rows appear under warm start, where they belong.

Significance is the paired test over matched replicates - seeds for BindingDB
and DrugBank, the ten precomputed folds for Yamanishi and Luo. Wilcoxon is
primary; at n=5 it cannot reach p<0.05 whatever the data does, so the paired
t-test is shown next to it rather than instead of it.

Usage:
  python report.py                     # both protocols, everything
  python report.py --protocol full
  python report.py --dataset yamanishi
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from aggregate import check_protocol, coldness, collect, mean_prior
from common.stats import build_table, compare_variants, format_cell

HERE = Path(__file__).resolve().parent
DATASETS = ["bindingdb", "drugbank", "yamanishi", "luo"]
SPLITS = ["random", "cold_drug", "cold_target"]
BALANCES = ["balanced", "unbalanced"]
OURS, BASE = "full", "dcgat_repro"   # overridable with --ours / --baseline

# A cell counts as a win only if the direction and the test agree. p is the
# paired t-test: Wilcoxon is reported too, but with five replicates it is
# incapable of returning anything below 0.05, so using it as the gate would
# declare every BindingDB and DrugBank cell a tie by construction.
ALPHA = 0.05


def _rows(runs, protocol, metric, want_cold):
    """One row per cell, filed by measured coldness rather than by name."""
    table = build_table(runs, protocol=protocol, metric=metric)
    stats = compare_variants(runs, ours=OURS, baseline=BASE,
                             protocol=protocol, metric=metric)
    out = []
    for ds in DATASETS:
        for split in SPLITS:
            for bal in BALANCES:
                key = (ds, split, bal)
                ours = table.get((ds, split, bal, OURS))
                base = table.get((ds, split, bal, BASE))
                if not ours or not base:
                    continue
                measured = coldness(runs, key)
                is_cold = measured == "cold"
                if is_cold != want_cold:
                    continue
                st = stats.get(key, {})
                out.append({
                    "dataset": ds, "split": split, "balance": bal,
                    "measured": measured,
                    "prior": mean_prior(runs, key, protocol),
                    "base": base, "ours": ours,
                    "delta": ours["mean"] - base["mean"],
                    "n": st.get("n_pairs", 0),
                    "t_p": st.get("ttest_p", float("nan")),
                    "w_p": st.get("wilcoxon_p", float("nan")),
                })
    return out


def _verdict(row):
    d, p = row["delta"], row["t_p"]
    if not np.isfinite(p) or row["n"] < 2:
        return "-"
    if p >= ALPHA:
        return "tie"
    return "WIN" if d > 0 else "loss"


def _section(lines, title, rows_auroc, rows_auprc):
    lines += [f"### {title}", ""]
    if not rows_auroc and not rows_auprc:
        lines += ["No paired cells yet.", ""]
        return
    lines += ["| dataset | split | balance | measured | prior | "
              "AUROC base | AUROC ours | dAUROC | p | "
              "AUPRC base | AUPRC ours | dAUPRC | p | n |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    by_key = {(r["dataset"], r["split"], r["balance"]): r for r in rows_auprc}
    for r in rows_auroc:
        k = (r["dataset"], r["split"], r["balance"])
        pr = by_key.get(k)
        if pr is None:
            continue
        lines.append(
            f"| {r['dataset']} | {r['split'].replace('cold_', 'cold ')} | "
            f"{r['balance']} | {r['measured']} | {r['prior']:.3f} | "
            f"{format_cell(r['base'])} | {format_cell(r['ours'])} | "
            f"{r['delta']:+.3f} {_verdict(r)} | {r['t_p']:.3f} | "
            f"{format_cell(pr['base'])} | {format_cell(pr['ours'])} | "
            f"{pr['delta']:+.3f} {_verdict(pr)} | {pr['t_p']:.3f} | "
            f"{r['n']} |")
    lines.append("")


def _tally(rows):
    v = [_verdict(r) for r in rows]
    return (v.count("WIN"), v.count("tie"), v.count("loss"),
            sum(1 for r in rows if r["delta"] > 0), len(rows))


def build(runs, protocol):
    lines = [f"## Protocol: {protocol}", ""]
    cold_roc = _rows(runs, protocol, "auroc", want_cold=True)
    cold_prc = _rows(runs, protocol, "auprc", want_cold=True)
    warm_roc = _rows(runs, protocol, "auroc", want_cold=False)
    warm_prc = _rows(runs, protocol, "auprc", want_cold=False)

    _section(lines, "Cold start (measured: test entity unseen in training)",
             cold_roc, cold_prc)
    _section(lines, "Warm start (includes the mislabelled cold-start folders)",
             warm_roc, warm_prc)

    lines += ["### Tally", "",
              "| section | metric | wins | ties | losses | "
              "cells with a positive delta |",
              "|---|---|---|---|---|---|"]
    for name, roc, prc in [("cold start", cold_roc, cold_prc),
                           ("warm start", warm_roc, warm_prc)]:
        for metric, rows in (("AUROC", roc), ("AUPRC", prc)):
            w, t, l, pos, n = _tally(rows)
            lines.append(f"| {name} | {metric} | {w} | {t} | {l} | "
                         f"{pos}/{n} |")
    lines += ["",
              f"A win is delta > 0 with paired-t p < {ALPHA}; a loss is "
              f"delta < 0 at the same threshold. Wilcoxon p is in the tables "
              f"above and in tables/significance_{protocol}.csv - it cannot "
              f"go below 0.05 on five replicates, so it is not the gate here.",
              ""]
    return lines


def main():
    global OURS, BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["full", "balanced", "both"],
                    default="both")
    ap.add_argument("--ours", default="full",
                    help="variant under test (default: full)")
    ap.add_argument("--baseline", default="dcgat_repro",
                    help="what to compare it against (default: dcgat_repro). "
                         "Use --ours full_tuned --baseline full to ask whether "
                         "a tuned setting actually beats the defaults.")
    args = ap.parse_args()

    OURS, BASE = args.ours, args.baseline

    runs = collect()
    if not runs:
        raise SystemExit("No run_*.json found. Train something first.")
    mode = check_protocol(runs)
    print(f"{len(runs)} runs, validation protocol: {mode}\n")

    lines = ["# Where the model stands", "",
             f"{len(runs)} runs, validation protocol `{mode}`. "
             f"Comparing `{OURS}` against `{BASE}`.", ""]
    protocols = ["full", "balanced"] if args.protocol == "both" else [args.protocol]
    for p in protocols:
        lines += build(runs, p)

    stem = "report" if (OURS, BASE) == ("full", "dcgat_repro")         else f"report_{OURS}_vs_{BASE}"
    out = HERE.parent / "Tables" / f"{stem}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
