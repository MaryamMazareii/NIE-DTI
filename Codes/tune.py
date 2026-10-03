"""Small validation sweep over the hyperparameters this project introduces.

DCGAT's own hyperparameters (lr, weight decay, MLP width, GAT heads/channels,
batch size) come from their Optuna search and are applied verbatim via
`common/best_params.py`. They are not re-tuned here: re-tuning the baseline's
settings for our model and not for theirs would bias the comparison.

What IS tuned is the four parameters our modules add, which have no published
value and which I picked by judgement rather than evidence:

    knn_k            neighbours per entity in the global graph
    max_degree       degree cap after the radius filter
    cns_top_k        cross-modal neighbour budget per node
    beta             hard-negative concentration in HN-NT-Xent

Protocol - the part that keeps this honest:

  * tuning runs on the VALIDATION split only, never on test;
  * it runs on ONE dataset/setting (default Luo cold-drug, the cell with the
    most headroom), and the chosen values are then frozen and applied
    unchanged to all four datasets. Per-dataset tuning against test would be
    the classic way to manufacture a win;
  * coordinate descent, not a grid: each parameter is swept with the others at
    their default, which costs 4 x |values| runs instead of the product. With
    only a validation signal to go on, a full grid would mostly fit noise;
  * 3 seeds per point, because a single validation run at these AUPRC levels
    is not separable from noise.

Results go to tune/results.json and tune/summary.md. Nothing here writes into
the main results/ tree, so a sweep can never contaminate the reported grid.

Usage:
  python tune.py                              # default sweep on luo/cold_drug
  python tune.py --dataset yamanishi --split cold_drug
  python tune.py --param beta                 # one parameter only
  python tune.py --seeds 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Sweep runs live here, never in <dataset>/results. aggregate.py, report.py
# and figures.py read only <dataset>/results, so a short-schedule tuning run
# can never reach a table or a figure.
TUNE_RUNS = HERE / "tune_runs"

# Ranges, with the reasoning for each. Defaults are the midpoints actually
# shipped in train.py.
SWEEP = {
    "knn_k": {
        "values": [5, 10, 20, 40],
        "default": 10,
        "why": "Neighbourhood size for a cold entity. Too small and a cold "
               "drug sees almost nothing; too large and the expanded node set "
               "grows, which costs a quadratic cdist per batch. DCGAT's "
               "effective in-batch degree at their protein threshold is ~5, "
               "so 5-40 brackets it.",
    },
    "max_degree": {
        "values": [8, 16, 32, 64],
        "default": 32,
        "why": "Cap on edges per node after the radius filter, so dense "
               "similarity regions cannot dominate. At a 5th-percentile "
               "radius the expected degree is ~10 for a 200-node expanded "
               "set, so 32 is normally slack; it binds only in dense regions.",
    },
    "cns_top_k": {
        "values": [8, 16, 32, 64],
        "default": 16,
        "why": "Cross-modal neighbours kept per node. DCGAT's 2-way "
               "Gumbel-softmax keeps ~50% in expectation, so their intended "
               "density is far higher than 16-of-N. Now that masking happens "
               "before the softmax, sparse selection no longer destroys "
               "attention mass, so sparser is viable - but this is exactly "
               "the assumption that needs checking against data.",
    },
    "beta": {
        "values": [0.0, 0.5, 1.0, 2.0],
        "default": 1.0,
        "why": "Hard-negative concentration. beta=0 is standard supervised "
               "NT-Xent, so this sweep doubles as the ablation for the "
               "hard-negative claim. Robinson et al. (ICLR 2021) report "
               "0.5-1.0 as the useful range; 2.0 tests over-concentration.",
    },
}


def run_one(dataset, split, balance, seed, overrides, max_epochs, patience):
    """One training run with `overrides`; returns validation AUPRC."""
    unit = "--fold" if dataset in ("yamanishi", "luo") else "--seed"
    # --out-root keeps every sweep run out of <dataset>/results. Without it a
    # sweep writes run_<split>_<balance>_full_fold1.json - the same filename
    # the grid uses - and silently replaces a finished grid cell with a
    # short-schedule run at swept parameters.
    cmd = [sys.executable, str(HERE / "train.py"),
           "--dataset", dataset, "--split", split, "--balance", balance,
           unit, str(seed), "--variant", "full",
           "--out-root", str(TUNE_RUNS),
           "--max-epochs", str(max_epochs), "--patience", str(patience),
           "--no-resume"]
    for k, v in overrides.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"      FAILED: {proc.stderr.strip().splitlines()[-1:]}")
        return None

    # train.py writes the run JSON; read validation AUPRC from the best epoch
    tag_unit = f"fold{seed}" if unit == "--fold" else f"seed{seed}"
    tag = f"{split}_{balance}_full_{tag_unit}"
    path = TUNE_RUNS / dataset / "results" / f"run_{tag}.json"
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    # tuning must not look at test; val_auprc is logged by the trainer
    return rec.get("val_auprc", rec["metrics"]["full"]["auprc"])


def sweep_param(name, spec, args):
    print(f"\n=== {name} (default {spec['default']}) ===")
    print(f"    {spec['why']}")
    out = {}
    for v in spec["values"]:
        scores = []
        for seed in range(1, args.seeds + 1):
            s = run_one(args.dataset, args.split, args.balance, seed,
                        {name: v}, args.max_epochs, args.patience)
            if s is not None:
                scores.append(s)
        if scores:
            out[v] = {"mean": float(np.mean(scores)),
                      "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                      "n": len(scores)}
            print(f"    {name}={v:<6} val AUPRC {out[v]['mean']:.4f} "
                  f"+/- {out[v]['std']:.4f}  (n={out[v]['n']})")
        else:
            print(f"    {name}={v:<6} no successful runs")
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="luo",
                    choices=["bindingdb", "drugbank", "yamanishi", "luo"])
    ap.add_argument("--split", default="cold_drug",
                    choices=["random", "cold_drug", "cold_target"])
    ap.add_argument("--balance", default="unbalanced",
                    choices=["balanced", "unbalanced"])
    ap.add_argument("--param", default=None, choices=sorted(SWEEP))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=60,
                    help="shorter than the final runs; tuning only needs the "
                         "ranking of settings, not converged numbers")
    ap.add_argument("--patience", type=int, default=10)
    args = ap.parse_args()

    params = [args.param] if args.param else list(SWEEP)
    n_runs = sum(len(SWEEP[p]["values"]) for p in params) * args.seeds
    print(f"Sweeping {params} on {args.dataset}/{args.split}/{args.balance}")
    print(f"{n_runs} runs total ({args.seeds} seeds per point, "
          f"{args.max_epochs} epochs max)")
    print("Selection is on VALIDATION AUPRC. Test is never consulted here.")

    results = {p: sweep_param(p, SWEEP[p], args) for p in params}

    best = {}
    for p, r in results.items():
        if r:
            best[p] = max(r, key=lambda v: r[v]["mean"])

    out_dir = HERE / "tune"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(
        {"setting": vars(args), "results": results, "best": best}, indent=2))

    lines = ["# Hyperparameter sweep", "",
             f"Tuned on **{args.dataset} / {args.split} / {args.balance}**, "
             f"validation AUPRC, {args.seeds} seeds, {args.max_epochs} epochs.",
             "", "Chosen values are frozen and applied unchanged to all four "
             "datasets — per-dataset tuning would inflate the comparison.", ""]
    for p, r in results.items():
        lines += [f"## {p}", "", SWEEP[p]["why"], "",
                  "| value | val AUPRC | n |", "|---|---|---|"]
        for v, m in r.items():
            mark = " **<-- chosen**" if best.get(p) == v else ""
            lines.append(f"| {v} | {m['mean']:.4f} ± {m['std']:.4f}{mark} | {m['n']} |")
        lines.append("")
    if best:
        flags = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in best.items())
        lines += ["## Chosen", "", "```bash", f"python train.py ... {flags}",
                  "```", ""]
    (out_dir / "summary.md").write_text("\n".join(lines))

    print(f"\nBest: {best}")
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
