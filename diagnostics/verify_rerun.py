"""Post-rerun validation for the Yamanishi_08 and Luo cells.

Run this after the reruns finish and BEFORE aggregate.py, report.py or
figures.py. It checks that the fold-selection defect is actually gone rather
than assuming it, and that the reruns are otherwise comparable to the
BindingDB and DrugBank runs that were never affected.

    python verify_rerun.py

Exit status 0 means every check passed. Anything else means do not build
tables from these runs yet; the failing check is printed with what it found.

What the defect was
-------------------
utils/process_yamanishi.py and utils/process_luo.py ignore
config['data_name'] and return all ten folds keyed 0-9. train.py used to take
key 0 unconditionally, so every run of a Yamanishi or Luo cell trained and
tested on fold 1 whatever --fold said. The ten "folds" differed only in the
unseeded 1% validation draw. BindingDB and DrugBank build their splits at run
time and were never affected.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFOLD = ["yamanishi", "luo"]
RUNTIME = ["bindingdb", "drugbank"]

# What the grid plus the hand-run full_tuned cells should produce.
EXPECTED = {"yamanishi": 200, "luo": 80}

failures: list[str] = []
notes: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL  {msg}")


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


def load(dataset: str) -> list[dict]:
    d = HERE.parent / "Results" / dataset / "results"
    out = []
    for p in sorted(d.glob("run_*.json")):
        try:
            with open(p) as fh:
                out.append(json.load(fh))
        except (OSError, ValueError) as e:
            fail(f"{p.name} is unreadable ({e}) - delete it and re-run that cell")
    return out


def main() -> int:
    print("=" * 72)
    print("1. Run counts")
    print("=" * 72)
    runs = {}
    for ds in PREFOLD + RUNTIME:
        runs[ds] = load(ds)
        n = len(runs[ds])
        if ds in EXPECTED:
            if n == EXPECTED[ds]:
                ok(f"{ds}: {n} runs")
            else:
                fail(f"{ds}: {n} runs, expected {EXPECTED[ds]} "
                     f"({'incomplete - resume the grid' if n < EXPECTED[ds] else 'extra runs present - check for stale files'})")
        else:
            ok(f"{ds}: {n} runs (untouched by the rerun)")

    print()
    print("=" * 72)
    print("2. THE DEFECT: do the ten folds evaluate ten different test sets?")
    print("=" * 72)
    for ds in PREFOLD:
        cells = defaultdict(dict)
        for r in runs[ds]:
            cells[(r["split"], r["balance"], r["variant"])][r["fold"]] = r
        for key in sorted(cells):
            by_fold = cells[key]
            if len(by_fold) < 2:
                continue
            hashes = {f: (r.get("test_set_hash")
                          or (r["split_audit"] or {}).get("test_fingerprint"))
                      for f, r in by_fold.items()}
            label = f"{ds}/{'/'.join(key)}"
            if any(h is None for h in hashes.values()):
                fail(f"{label}: no test-set hash recorded - these runs predate "
                     f"the fix in train.py. Delete and re-run them.")
                continue
            distinct = len(set(hashes.values()))
            if distinct == len(by_fold):
                sizes = sorted({r["metrics"]["full"]["n"] for r in by_fold.values()})
                priors = sorted({round(r["metrics"]["full"]["prior"], 4)
                                 for r in by_fold.values()})
                ok(f"{label}: {distinct}/{len(by_fold)} distinct test sets, "
                   f"n {sizes[0]}-{sizes[-1]}, prior {priors[0]}-{priors[-1]}")
            else:
                dupes = defaultdict(list)
                for f, h in hashes.items():
                    dupes[h].append(f)
                shared = {h: fs for h, fs in dupes.items() if len(fs) > 1}
                fail(f"{label}: only {distinct} distinct test sets across "
                     f"{len(by_fold)} folds. Folds sharing a test set: "
                     f"{[sorted(fs) for fs in shared.values()]}")

    print()
    print("=" * 72)
    print("3. Split audit, now measured per fold rather than on fold 1 only")
    print("=" * 72)
    # diag_splits.py reads the shipped CSVs directly and was never affected by
    # the defect; this cross-checks that the per-run audit now agrees with it.
    for ds in PREFOLD:
        per_cell = defaultdict(list)
        for r in runs[ds]:
            per_cell[(r["split"], r["balance"])].append(r)
        for key in sorted(per_cell):
            split = key[0]
            if split == "random":
                continue
            field = ("frac_unseen_drug" if split == "cold_drug"
                     else "frac_unseen_target")
            vals = sorted({round(r["split_audit"][field], 4)
                           for r in per_cell[key]})
            label = f"{ds}/{'/'.join(key)}"
            if len(vals) == 1:
                notes.append(f"{label}: every fold reports {field} = {vals[0]} "
                             f"- identical across folds; confirm against "
                             f"`python diag_splits.py`")
            verdict = ("cold on every fold" if min(vals) > 0.99 else
                       "NOT cold on any fold" if max(vals) < 0.99 else
                       "MIXED across folds - report per fold, not pooled")
            print(f"  ----  {label}: {field} {vals[0]}-{vals[-1]} -> {verdict}")

    print()
    print("=" * 72)
    print("4. Protocol uniformity across all four datasets")
    print("=" * 72)
    allruns = [r for ds in PREFOLD + RUNTIME for r in runs[ds]]
    for field, getter in [
        ("val_mode", lambda r: r.get("val_mode")),
        ("precision", lambda r: r.get("precision")),
        ("patience", lambda r: r.get("patience")),
        ("min_delta", lambda r: r.get("min_delta")),
        ("radius_init", lambda r: r.get("radius_init")),
        ("threshold_source", lambda r: r["metrics"]["full"].get("threshold_source")),
    ]:
        vals = {getter(r) for r in allruns}
        if len(vals) == 1:
            ok(f"{field}: {vals.pop()} for all {len(allruns)} runs")
        else:
            fail(f"{field} is not uniform: {sorted(map(str, vals))}. "
                 f"Tables built from a mixture are not interpretable.")

    thr_test = [r for r in allruns
                if r["metrics"]["full"].get("threshold_source") != "validation"]
    if thr_test:
        fail(f"{len(thr_test)} run(s) scored threshold-dependent metrics at a "
             f"threshold taken from the test set. F1/precision/recall from "
             f"those runs are optimistic and must not be reported.")
    else:
        ok("every F1/precision/recall threshold came from validation")

    dry = [r for r in allruns if r.get("dry_run")]
    if dry:
        fail(f"{len(dry)} dry-run (2-epoch) result(s) present - delete them")
    else:
        ok("no dry-run results present")

    print()
    print("=" * 72)
    print("5. Training sanity")
    print("=" * 72)
    degen = [r for r in allruns
             if r.get("total_graph_batches")
             and r["degenerate_batches"] / r["total_graph_batches"] > 0.01]
    if degen:
        fail(f"{len(degen)} run(s) had >1% of batches collapse to self-loops; "
             f"the similarity graph was empty and the attention layers were "
             f"effectively an MLP. Check --radius-percentile.")
    else:
        ok("no run had a collapsed similarity graph")

    tiny = [r for r in allruns if r.get("n_val", 0) < 50]
    if tiny:
        notes.append(
            f"{len(tiny)} run(s) selected the checkpoint and the F1 threshold "
            f"on fewer than 50 validation pairs (smallest: "
            f"{min(r['n_val'] for r in tiny)}). This is a property of "
            f"--val-mode inherit, not a bug, but it belongs in the Methods "
            f"and in the Limitations.")

    stopped_at_max = [r for r in allruns if r["epochs_run"] >= 199]
    if stopped_at_max:
        notes.append(f"{len(stopped_at_max)} run(s) reached the 200-epoch cap "
                     f"rather than stopping early.")

    print()
    print("=" * 72)
    if notes:
        print("NOTES (not failures, but they belong in the manuscript)")
        for n in notes:
            print(f"  * {n}")
        print("=" * 72)
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED - do not build tables yet.")
        return 1
    print("All checks passed. Safe to run:")
    print("    python aggregate.py && python report.py && python figures.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
