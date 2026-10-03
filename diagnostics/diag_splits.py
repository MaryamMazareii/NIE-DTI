"""Are the cold-start folds actually cold?

A cold-drug split means no test drug was seen in training; a cold-target split
means no test protein was seen. This checks that property directly on the fold
CSVs that DTI-LM ships and DCGAT-DTI consumes, for every fold of both
prefold datasets.

Reported per fold: the fraction of test PAIRS whose drug (or protein) never
appears in the training file. A genuine cold-drug fold scores 100% on the drug
column; anything less means the held-out entity was seen during training and
the setting is not what its directory name says.
"""

from __future__ import annotations

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "DCGAT-DTI" / "data"
ROOTS = {"luo": DATA / "luo's_dataset" / "data_folds",
         "yamanishi": DATA / "yamanishi_08" / "data_folds"}
SUBS = ["drug_coldstart", "protein_coldstart", "warm_start_1_1",
        "warm_start_1_10"]


def rows(p):
    with open(p, newline="", encoding="utf8") as fh:
        return list(csv.DictReader(fh))


def audit():
    """Measure every shipped fold directory. Returns a list of dicts.

    Separated from the printing so figures.py can draw the same measurement
    rather than a second implementation of it - the figure and the console
    output can then never disagree.
    """
    out = []
    for ds, root in ROOTS.items():
        for sub in SUBS:
            d = root / sub
            if not d.exists():
                continue
            folds = []
            for f in range(1, 11):
                tr_p, te_p = d / f"train_fold_{f}.csv", d / f"test_fold_{f}.csv"
                if not (tr_p.exists() and te_p.exists()):
                    continue
                tr, te = rows(tr_p), rows(te_p)
                trd = {r["head"] for r in tr}
                trp = {r["tail"] for r in tr}
                folds.append({
                    "fold": f, "n_test": len(te),
                    "drug": sum(1 for r in te if r["head"] not in trd) / len(te),
                    "prot": sum(1 for r in te if r["tail"] not in trp) / len(te),
                })
            if not folds:
                continue
            md = sum(x["drug"] for x in folds) / len(folds)
            mp = sum(x["prot"] for x in folds) / len(folds)
            want = ("drug" if "drug" in sub else
                    "protein" if "protein" in sub else None)
            got = md if want == "drug" else mp if want == "protein" else None
            out.append({
                "dataset": ds, "directory": sub, "folds": folds,
                "mean_drug": md, "mean_prot": mp,
                "claims": want, "measured": got,
                "is_cold": bool(want is not None and got > 0.99),
                "verdict": ("n/a - warm by design" if want is None else
                            "COLD as labelled" if got > 0.99 else
                            f"NOT COLD - only {got:.1%} of test pairs "
                            f"hold out an unseen {want}"),
            })
    return out


def main():
    for a in audit():
        print()
        print(f"=== {a['dataset']} / {a['directory']}")
        print(f"    {'fold':<6}{'test pairs':>11}"
              f"{'unseen drug':>14}{'unseen prot':>14}")
        for x in a["folds"]:
            print(f"    {x['fold']:<6}{x['n_test']:>11}"
                  f"{x['drug']:>13.1%}{x['prot']:>13.1%}")
        print(f"    mean: drug {a['mean_drug']:.1%}, "
              f"protein {a['mean_prot']:.1%}  ->  {a['verdict']}")


if __name__ == "__main__":
    main()
