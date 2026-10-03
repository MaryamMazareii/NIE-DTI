"""Publication figures, built from saved per-run results and predictions.

Reads <dataset>/results/{run_*.json, preds_*.npz} and writes to figures/.
Nothing here retrains anything, so figures can be regenerated and restyled
without touching the GPU.

  fig1_coldstart_bars.(png|pdf)   ours vs DCGAT on cold-start cells, with
                                  std error bars - the headline figure
  fig2_ablation.(png|pdf)         per-module contribution (delta from full)
  fig3_pr_curves.(png|pdf)        PR curves with the random-baseline line
                                  drawn at the prior, so the reader can see
                                  how much of AUPRC is the class balance
  fig4_protocol_effect.(png|pdf)  the same predictions scored full vs
                                  balanced - why published numbers disagree
  fig5_prior_vs_auprc.(png|pdf)   AUPRC against positive prior across all
                                  cells, with the y=prior random line
  fig9_warmstart.(png|pdf)        the warm-start counterpart of fig1, AUROC
                                  and AUPRC side by side, with the
                                  mislabelled cold-start folders hatched
  fig10_spider_{cold,warm}.       ours vs the baseline, one axis per cell,
    (png|pdf)                     AUROC and AUPRC panels; cold and warm are
                                  separate figures on purpose
  fig11_ablation_heatmap.         every ablation against the full model, per
    (png|pdf)                     cold cell, so a module that helps on one
                                  dataset and hurts on another is visible
  fig12_ablation_spider.(png|pdf) the full model against every ablation, one
                                  axis per cold-start cell
  fig13_split_audit.(png|pdf)     what each shipped fold directory actually
                                  holds out, measured from the CSVs - the
                                  mislabelling finding, drawn
  fig14_reproduction_gap.         published numbers against this repo's
    (png|pdf)                     reproduction of the same released code

Usage:
  python figures.py                # all
  python figures.py --only fig2
  python figures.py --format pdf
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.stats import aggregate, load_runs  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent / "Figures"
DATASETS = ["bindingdb", "drugbank", "yamanishi", "luo"]
PRETTY = {"bindingdb": "BindingDB", "drugbank": "DrugBank",
          "yamanishi": "Yamanishi_08", "luo": "Luo"}
COLD = ["cold_drug", "cold_target"]
SPLITS_ALL = ["random", "cold_drug", "cold_target"]

# One list, used by every ablation figure, so fig2, fig11 and fig12 can never
# disagree about which variants are ablations or what they are called.
ABLATIONS = ["no_globalgraph", "no_cns", "no_hardneg", "no_contrastive",
             "cns_soft", "no_ecfp", "with_proj", "no_profiles",
             "no_ecfp_profiles", "with_coldsim", "no_csls"]
ABLATION_LABELS = {
    "no_globalgraph": "- global graph", "no_cns": "- CNS",
    "no_hardneg": "- hard negatives", "no_contrastive": "- contrastive",
    "cns_soft": "soft CNS", "no_ecfp": "- ECFP metric",
    "with_proj": "+ projection", "no_profiles": "- profiles",
    "no_ecfp_profiles": "- ECFP, keep profiles", "with_coldsim": "+ cold sim",
    "no_csls": "- CSLS",
}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
})


def collect():
    runs = []
    for d in DATASETS:
        runs.extend(load_runs(HERE.parent / "Results" / d / "results"))
    # a 2-epoch wiring check is not a measurement and must not be plotted
    return [r for r in runs if not r.get("dry_run")]


def save(fig, name, fmts):
    FIGDIR.mkdir(exist_ok=True)
    for fmt in fmts:
        p = FIGDIR / f"{name}.{fmt}"
        fig.savefig(p)
        print(f"  wrote {p.relative_to(HERE)}")
    plt.close(fig)


def _cells(runs, protocol, metric, variant, splits):
    """{(dataset, split, balance): aggregate} for one variant."""
    buckets = defaultdict(list)
    for r in runs:
        if r["variant"] != variant or r["split"] not in splits:
            continue
        v = r["metrics"].get(protocol, {}).get(metric)
        buckets[(r["dataset"], r["split"], r["balance"])].append(v)
    return {k: aggregate(v) for k, v in buckets.items()}


def fig1_coldstart(runs, fmts, protocol="full"):
    ours = _cells(runs, protocol, "auprc", "full", COLD)
    base = _cells(runs, protocol, "auprc", "dcgat_repro", COLD)
    keys = sorted(set(ours) & set(base))
    if not keys:
        print("  fig1: no paired cold-start cells yet")
        return

    labels = [f"{PRETTY[d]}\n{s.replace('cold_', 'cold ')}\n{b}"
              for d, s, b in keys]
    x = np.arange(len(keys))
    w = 0.38

    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(keys)), 4.2))
    ax.bar(x - w / 2, [base[k]["mean"] for k in keys], w,
           yerr=[base[k]["std"] for k in keys], capsize=3,
           label="DCGAT-DTI (reproduced)", color="#9aa5b1")
    ax.bar(x + w / 2, [ours[k]["mean"] for k in keys], w,
           yerr=[ours[k]["std"] for k in keys], capsize=3,
           label="HNC-GAT (ours)", color="#2b6cb0")

    for i, k in enumerate(keys):
        d = ours[k]["mean"] - base[k]["mean"]
        ax.annotate(f"{d:+.3f}",
                    (i, max(ours[k]["mean"], base[k]["mean"]) + 0.03),
                    ha="center", fontsize=8,
                    color="#2f855a" if d > 0 else "#c53030")

    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel(f"AUPRC ({protocol} protocol)")
    ax.set_title("Cold-start performance, mean $\\pm$ std over replicates")
    ax.legend(frameon=False, loc="lower left")
    # headroom above the tallest bar so the delta annotations are not clipped
    top = max(max(ours[k]["mean"] for k in keys),
              max(base[k]["mean"] for k in keys))
    ax.set_ylim(0, min(1.15, top + 0.12))
    save(fig, f"fig1_coldstart_bars_{protocol}", fmts)


def fig2_ablation(runs, fmts, protocol="full"):
    ablations, nice = ABLATIONS, ABLATION_LABELS

    full = _cells(runs, protocol, "auprc", "full", COLD)
    rows, deltas = [], []
    for ab in ablations:
        cells = _cells(runs, protocol, "auprc", ab, COLD)
        shared = sorted(set(full) & set(cells))
        if not shared:
            continue
        d = [full[k]["mean"] - cells[k]["mean"] for k in shared]
        rows.append(nice[ab])
        deltas.append(d)
    if not rows:
        print("  fig2: no ablation runs yet")
        return

    fig, ax = plt.subplots(figsize=(6.5, 0.6 * len(rows) + 2))
    means = [np.mean(d) for d in deltas]
    stds = [np.std(d) for d in deltas]
    y = np.arange(len(rows))
    colors = ["#2f855a" if m > 0 else "#c53030" for m in means]
    ax.barh(y, means, xerr=stds, capsize=3, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, rows)
    ax.set_xlabel("AUPRC lost when the component is removed\n"
                  "(positive = the component helps)")
    ax.set_title(f"Module contribution, cold-start cells ({protocol})")
    save(fig, f"fig2_ablation_{protocol}", fmts)


def fig3_pr_curves(runs, fmts):
    from sklearn.metrics import average_precision_score, precision_recall_curve

    picks = []
    for d in DATASETS:
        for s in COLD:
            hits = [r for r in runs
                    if r["dataset"] == d and r["split"] == s
                    and r["variant"] == "full"]
            if hits:
                picks.append(hits[0])
    if not picks:
        print("  fig3: no runs yet")
        return

    n = len(picks)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow),
                             squeeze=False)

    for ax, r in zip(axes.ravel(), picks):
        unit = r.get("replication_unit", f"seed{r['seed']}")
        tag = f"{r['split']}_{r['balance']}_{r['variant']}_{unit}"
        npz = HERE.parent / "Results" / r["dataset"] / "results" / f"preds_{tag}.npz"
        if not npz.exists():
            ax.set_visible(False)
            continue
        z = np.load(npz)
        y, s = z["y"], z["s"]
        prec, rec, _ = precision_recall_curve(y, s)
        prior = float(y.mean())
        ax.plot(rec, prec, lw=1.6, color="#2b6cb0",
                label=f"AUPRC={average_precision_score(y, s):.3f}")
        ax.axhline(prior, ls="--", lw=1, color="#c53030",
                   label=f"random = prior = {prior:.3f}")
        ax.set_title(f"{PRETTY[r['dataset']]} - {r['split']}", fontsize=9)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    for ax in axes.ravel()[len(picks):]:
        ax.set_visible(False)
    fig.suptitle("Precision-recall, with the random baseline at the class prior",
                 fontsize=10)
    save(fig, "fig3_pr_curves", fmts)


def fig4_protocol_effect(runs, fmts):
    """The same predictions, scored two ways."""
    pts = [(r["metrics"]["full"]["auprc"], r["metrics"]["balanced"]["auprc"],
            r["metrics"]["full"]["prior"])
           for r in runs if r["variant"] == "full"
           and r["metrics"].get("balanced", {}).get("auprc") is not None]
    if not pts:
        print("  fig4: no runs yet")
        return
    f, b, pr = map(np.array, zip(*pts))

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    sc = ax.scatter(f, b, c=pr, cmap="viridis", s=42, edgecolor="k", lw=0.4)
    lo = min(f.min(), b.min()) - 0.05
    ax.plot([lo, 1], [lo, 1], "k--", lw=0.9, label="equal")
    plt.colorbar(sc, ax=ax, label="positive prior of the full test set")
    ax.set_xlabel("AUPRC, full test set (natural prior)")
    ax.set_ylabel("AUPRC, negatives undersampled to 1:1")
    ax.set_title("Identical predictions, two protocols\n"
                 "the gap is the class balance, not the model", fontsize=9.5)
    ax.legend(frameon=False)
    save(fig, "fig4_protocol_effect", fmts)


def fig5_prior_vs_auprc(runs, fmts):
    pts = defaultdict(list)
    for r in runs:
        if r["variant"] not in ("full", "dcgat_repro"):
            continue
        m = r["metrics"]["full"]
        pts[r["variant"]].append((m["prior"], m["auprc"]))
    if not pts:
        print("  fig5: no runs yet")
        return

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    style = {"full": ("#2b6cb0", "o", "HNC-GAT (ours)"),
             "dcgat_repro": ("#9aa5b1", "s", "DCGAT-DTI (reproduced)")}
    allp = []
    for v, vals in pts.items():
        p, a = zip(*vals)
        allp += list(p)
        c, mk, lab = style[v]
        ax.scatter(p, a, c=c, marker=mk, s=38, label=lab,
                   edgecolor="k", lw=0.3, alpha=0.85)
    xs = np.linspace(min(allp) * 0.8, max(allp) * 1.1, 50)
    ax.plot(xs, xs, "r--", lw=1, label="random classifier (AUPRC = prior)")
    ax.set_xlabel("Positive prior")
    ax.set_ylabel("AUPRC (full protocol)")
    ax.set_title("AUPRC must be read against its prior", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig5_prior_vs_auprc", fmts)


def fig6_roc_curves(runs, fmts):
    """ROC alongside PR. AUROC is prior-independent, so unlike the PR panel
    these curves are directly comparable across balanced and unbalanced
    settings - worth showing for exactly that reason."""
    from sklearn.metrics import roc_auc_score, roc_curve

    picks = []
    for d in DATASETS:
        for sp in COLD:
            for variant in ("full", "dcgat_repro"):
                hits = [r for r in runs if r["dataset"] == d
                        and r["split"] == sp and r["variant"] == variant]
                if hits:
                    picks.append(hits[0])
    if not picks:
        print("  fig6: no runs yet")
        return

    cells = sorted({(r["dataset"], r["split"]) for r in picks})
    ncol = min(3, len(cells))
    nrow = int(np.ceil(len(cells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow),
                             squeeze=False)
    colours = {"full": "#2b6cb0", "dcgat_repro": "#9aa5b1"}
    names = {"full": "HNC-GAT (ours)", "dcgat_repro": "DCGAT (repro)"}

    for ax, (d, sp) in zip(axes.ravel(), cells):
        for variant in ("dcgat_repro", "full"):
            hit = next((r for r in picks if r["dataset"] == d
                        and r["split"] == sp and r["variant"] == variant), None)
            if hit is None:
                continue
            unit = hit.get("replication_unit", f"seed{hit['seed']}")
            tag = f"{hit['split']}_{hit['balance']}_{variant}_{unit}"
            npz = HERE.parent / "Results" / d / "results" / f"preds_{tag}.npz"
            if not npz.exists():
                continue
            z = np.load(npz)
            fpr, tpr, _ = roc_curve(z["y"], z["s"])
            ax.plot(fpr, tpr, lw=1.6, color=colours[variant],
                    label=f"{names[variant]} {roc_auc_score(z['y'], z['s']):.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"{PRETTY[d]} - {sp.replace('cold_', 'cold ')}", fontsize=9)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    save(fig, "fig6_roc_curves", fmts)


def fig7_training_curves(runs, fmts):
    """Loss and validation AUC per epoch, from the history saved in each run.

    Reviewers ask whether the extra parameters in the full model simply had
    not converged; this is the figure that answers it.
    """
    have = [r for r in runs if r.get("history", {}).get("epoch")]
    if not have:
        print("  fig7: no runs carry an epoch history")
        return
    cells = sorted({(r["dataset"], r["split"]) for r in have})[:6]
    ncol = min(3, len(cells))
    nrow = int(np.ceil(len(cells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow),
                             squeeze=False)
    colours = {"full": "#2b6cb0", "dcgat_repro": "#9aa5b1"}

    for ax, (d, sp) in zip(axes.ravel(), cells):
        ax2 = ax.twinx()
        for variant, c in colours.items():
            hit = next((r for r in have if r["dataset"] == d
                        and r["split"] == sp and r["variant"] == variant), None)
            if hit is None:
                continue
            h = hit["history"]
            # histories from interrupted or resumed runs can be ragged, so
            # truncate every series to the shortest before plotting
            n = min(len(h["epoch"]), len(h["train_loss"]))
            ax.plot(h["epoch"][:n], h["train_loss"][:n], color=c, lw=1.4,
                    label=f"{variant} train loss")
            if h.get("val_auc"):
                m = min(len(h["epoch"]), len(h["val_auc"]))
                ax2.plot(h["epoch"][:m], h["val_auc"][:m],
                         color=c, lw=1.2, ls="--")
        ax.set_title(f"{PRETTY[d]} - {sp.replace('cold_', 'cold ')}", fontsize=9)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train loss")
        ax2.set_ylabel("Val AUC (dashed)")
        ax.legend(frameon=False, fontsize=7)
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    save(fig, "fig7_training_curves", fmts)


def fig8_replicate_spread(runs, fmts, protocol="full"):
    """Box plot of AUPRC across replicates, per cold-start cell.

    Makes the run-to-run variance visible. At cold-start AUPRC levels the
    spread is often comparable to the effect size, and hiding it behind a mean
    is how small differences get over-claimed.
    """
    groups, labels, colours = [], [], []
    for d in DATASETS:
        for sp in COLD:
            for variant, c in (("dcgat_repro", "#9aa5b1"), ("full", "#2b6cb0")):
                vals = [r["metrics"][protocol]["auprc"] for r in runs
                        if r["dataset"] == d and r["split"] == sp
                        and r["variant"] == variant
                        and r["metrics"].get(protocol, {}).get("auprc") is not None]
                if len(vals) >= 2:
                    groups.append(vals)
                    labels.append("\n".join(
                        [PRETTY[d][:6], sp[5:], variant[:5]]))
                    colours.append(c)
    if not groups:
        print("  fig8: need >=2 replicates per cell")
        return
    fig, ax = plt.subplots(figsize=(max(7, 0.8 * len(groups)), 4.2))
    bp = ax.boxplot(groups, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], colours):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=6.5)
    ax.set_ylabel(f"AUPRC ({protocol})")
    ax.set_title("Spread across replicates - cold-start cells")
    save(fig, f"fig8_replicate_spread_{protocol}", fmts)


def fig9_warmstart(runs, fmts, protocol="full"):
    """The warm-start counterpart of fig1, on both metrics.

    The cold-start claim is the paper's point, but a reviewer will ask what
    the same model does in the standard setting - a method that wins cold and
    collapses warm is a method that traded away the common case. Random splits
    are warm by construction; the three mislabelled cold-start folders are
    warm by measurement, and are drawn here with a hatched bar so they are
    never mistaken for the cold-start figure.
    """
    warm_splits = ["random", "cold_drug", "cold_target"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    drew = False
    for ax, metric in zip(axes, ("auroc", "auprc")):
        ours = _cells(runs, protocol, metric, "full", warm_splits)
        base = _cells(runs, protocol, metric, "dcgat_repro", warm_splits)
        keys = [k for k in sorted(set(ours) & set(base))
                if k[1] == "random" or _is_mislabelled(runs, k)]
        if not keys:
            continue
        drew = True
        x = np.arange(len(keys))
        w = 0.38
        hatch = ["" if k[1] == "random" else "//" for k in keys]
        b1 = ax.bar(x - w / 2, [base[k]["mean"] for k in keys], w,
                    yerr=[base[k]["std"] for k in keys], capsize=3,
                    label="DCGAT-DTI (reproduced)", color="#9aa5b1")
        b2 = ax.bar(x + w / 2, [ours[k]["mean"] for k in keys], w,
                    yerr=[ours[k]["std"] for k in keys], capsize=3,
                    label="HNC-GAT (ours)", color="#2b6cb0")
        for bar, h in zip(list(b1) + list(b2), hatch + hatch):
            bar.set_hatch(h)
        for i, k in enumerate(keys):
            d = ours[k]["mean"] - base[k]["mean"]
            ax.annotate(f"{d:+.3f}",
                        (i, max(ours[k]["mean"], base[k]["mean"]) + 0.02),
                        ha="center", fontsize=7,
                        color="#2f855a" if d > 0 else "#c53030")
        labels = ["\n".join([PRETTY[d][:9], sp.replace("cold_", "cold "), b])
                  for d, sp, b in keys]
        ax.set_xticks(x, labels, fontsize=6.5)
        ax.set_ylabel(f"{metric.upper()} ({protocol} protocol)")
        ax.set_ylim(0, 1.08)
    if not drew:
        plt.close(fig)
        print("  fig9: no paired warm-start cells yet")
        return
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.suptitle("Warm start - hatched bars are folders labelled cold start "
                 "whose test entities all appear in training", fontsize=9.5)
    save(fig, f"fig9_warmstart_{protocol}", fmts)


def _is_mislabelled(runs, key):
    """True when a cell named for cold start measures as warm."""
    sub = [r for r in runs
           if (r["dataset"], r["split"], r["balance"]) == key
           and r.get("split_audit")]
    if not sub:
        return False
    return not any(bool(r["split_audit"].get("is_cold_as_labelled"))
                   for r in sub)


def _is_cold(runs, key):
    sub = [r for r in runs
           if (r["dataset"], r["split"], r["balance"]) == key
           and r.get("split_audit")]
    if not sub or sub[0]["split"] == "random":
        return False
    return all(bool(r["split_audit"].get("is_cold_as_labelled")) for r in sub)


def _short(key):
    d, sp, bal = key
    return "\n".join([PRETTY[d][:9], sp.replace("cold_", "cold "),
                      "bal" if bal == "balanced" else "unbal"])


def _radar_axes(ax, labels, floor, top):
    n = len(labels)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ax.set_xticks(ang)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(floor, top)
    # radial tick labels sit between two spokes, not on one, or they collide
    # with the axis label drawn at angle 0
    ax.set_rlabel_position(180.0 / n)
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(alpha=0.35)
    return np.concatenate([ang, ang[:1]])


def fig10_spider(runs, fmts, protocol="full", scope="cold"):
    """Ours against the baseline on every cell, one axis per cell.

    A radar reads as a shape, and shape is easy to over-read: the enclosed
    area has no meaning, and it changes if the axes are reordered. So the
    radial range is stated on the figure and the per-axis delta is printed
    next to each label - the numbers, not the polygon, carry the claim.

    Cold and warm cells are drawn as separate figures. Putting both on one
    radar would make the shape a statement about the split difficulty, which
    is already known, instead of about the two models.
    """
    want_cold = scope == "cold"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6),
                             subplot_kw={"projection": "polar"})
    drew = False
    for ax, metric in zip(axes, ("auroc", "auprc")):
        ours = _cells(runs, protocol, metric, "full", SPLITS_ALL)
        base = _cells(runs, protocol, metric, "dcgat_repro", SPLITS_ALL)
        keys = [k for k in sorted(set(ours) & set(base))
                if _is_cold(runs, k) == want_cold]
        if len(keys) < 3:
            ax.set_visible(False)
            continue
        drew = True
        o = [ours[k]["mean"] for k in keys]
        b = [base[k]["mean"] for k in keys]
        lo = min(min(o), min(b))
        floor = max(0.0, np.floor((lo - 0.05) * 10) / 10)
        top = min(1.0, max(max(o), max(b)) + 0.05)

        labels = [f"{_short(k)}\n{oi - bi:+.3f}" for k, oi, bi in zip(keys, o, b)]
        ang = _radar_axes(ax, labels, floor, top)
        for vals, name, colour in ((b, "DCGAT-DTI (reproduced)", "#9aa5b1"),
                                   (o, "HNC-GAT (ours)", "#2b6cb0")):
            v = np.concatenate([vals, vals[:1]])
            ax.plot(ang, v, lw=1.8, color=colour, label=name)
            ax.fill(ang, v, color=colour, alpha=0.15)
        ax.set_title(f"{metric.upper()}  (radial axis {floor:.2f}-{top:.2f}, "
                     f"not 0-1)", fontsize=9, pad=18)
    if not drew:
        plt.close(fig)
        print(f"  fig10 ({scope}): need >=3 paired {scope} cells")
        return
    handles, labels_ = [a for a in axes if a.get_visible()][0].\
        get_legend_handles_labels()
    fig.legend(handles, labels_, frameon=False, ncol=2, fontsize=9,
               loc="lower center")
    fig.suptitle(f"{'Cold' if want_cold else 'Warm'}-start cells, "
                 f"{protocol} protocol - ours vs the baseline "
                 f"(mean over replicates)", fontsize=10)
    save(fig, f"fig10_spider_{scope}_{protocol}", fmts)


def fig11_ablation_heatmap(runs, fmts, protocol="full", metric="auprc"):
    """Every ablation against `full`, per cold-start cell.

    fig2 averages each module's effect across cells, which hides the case
    where a module helps on one dataset and hurts on another. This keeps the
    cells separate: one row per variant, one column per cell, coloured by how
    much the full model gains over that variant. Red means the variant beat
    the full model - a module that is costing accuracy, which is worth
    knowing before it goes in the paper as a contribution.
    """
    from common.stats import compare_variants

    variants = [v for v in ABLATIONS]
    nice = ABLATION_LABELS
    cold_keys = None
    rows, matrix = [], []
    for ab in variants:
        cmp = compare_variants(runs, ours="full", baseline=ab,
                               protocol=protocol, metric=metric)
        cells = {k: v for k, v in cmp.items() if _is_cold(runs, k)}
        if not cells:
            continue
        if cold_keys is None:
            cold_keys = sorted(cells)
        rows.append(nice.get(ab, ab))
        matrix.append([cells.get(k, {}).get("mean_delta", np.nan)
                       for k in cold_keys])
    if not rows:
        print("  fig11: no ablation runs yet")
        return

    m = np.array(matrix, dtype=float)
    lim = float(np.nanmax(np.abs(m))) or 0.01
    fig, ax = plt.subplots(figsize=(1.5 * len(cold_keys) + 3.5,
                                    0.45 * len(rows) + 2.2))
    im = ax.imshow(m, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cold_keys)),
                  [_short(k) for k in cold_keys], fontsize=6.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isnan(m[i, j]):
                continue
            ax.text(j, i, f"{m[i, j]:+.3f}", ha="center", va="center",
                    fontsize=6.5,
                    color="black" if abs(m[i, j]) < 0.6 * lim else "white")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8,
                 label=f"{metric.upper()} gained by the full model")
    ax.set_title(f"Ablations on genuinely cold cells ({protocol} protocol)\n"
                 f"green = the component helps, red = it costs accuracy",
                 fontsize=9.5)
    save(fig, f"fig11_ablation_heatmap_{protocol}", fmts)


def fig12_ablation_spider(runs, fmts, protocol="full", metric="auprc"):
    """The full model against each ablation, one axis per cold-start cell."""
    full = _cells(runs, protocol, metric, "full", COLD)
    keys = [k for k in sorted(full) if _is_cold(runs, k)]
    if len(keys) < 3:
        print("  fig12: need >=3 cold cells")
        return

    series = []
    for ab in ABLATIONS:
        cells = _cells(runs, protocol, metric, ab, COLD)
        if not all(k in cells for k in keys):
            continue
        series.append((ABLATION_LABELS.get(ab, ab),
                       [cells[k]["mean"] for k in keys]))
    if not series:
        print("  fig12: no ablation runs yet")
        return

    o = [full[k]["mean"] for k in keys]
    lo = min([min(v) for _, v in series] + [min(o)])
    hi = max([max(v) for _, v in series] + [max(o)])
    floor = max(0.0, np.floor((lo - 0.05) * 10) / 10)

    fig, ax = plt.subplots(figsize=(8.5, 6.5),
                           subplot_kw={"projection": "polar"})
    ang = _radar_axes(ax, [_short(k) for k in keys], floor, min(1.0, hi + 0.05))
    cmap = plt.get_cmap("tab20")
    for i, (name, vals) in enumerate(series):
        v = np.concatenate([vals, vals[:1]])
        ax.plot(ang, v, lw=1.1, alpha=0.85, color=cmap(i % 20), label=name)
    v = np.concatenate([o, o[:1]])
    ax.plot(ang, v, lw=2.6, color="#2b6cb0", label="full (ours)")
    ax.fill(ang, v, color="#2b6cb0", alpha=0.12)
    ax.set_title(f"{metric.upper()} per cold-start cell, full model against "
                 f"each ablation\n(radial axis starts at {floor:.2f}, not 0)",
                 fontsize=9.5, pad=22)
    ax.legend(frameon=False, fontsize=7, loc="upper right",
              bbox_to_anchor=(1.38, 1.12))
    save(fig, f"fig12_ablation_spider_{protocol}", fmts)


def fig13_split_audit(runs, fmts):
    """What each shipped fold directory holds out, measured from the CSVs.

    This is the finding, drawn: a directory called `drug_coldstart` is a claim,
    and the bar is the measurement. A genuine cold-drug split reaches 100% on
    the entity it names; three of the four reach 0%. Nothing about the model
    enters this figure - it reads DTI-LM's fold files directly, so it holds
    whatever anyone trains on them.
    """
    import diag_splits

    audit = [a for a in diag_splits.audit() if a["claims"] is not None]
    if not audit:
        print("  fig13: no fold directories found")
        return

    labels, vals, colours, folds = [], [], [], []
    for a in audit:
        labels.append(f"{PRETTY[a['dataset']]}\n{a['directory']}")
        vals.append(a["measured"])
        colours.append("#2f855a" if a["is_cold"] else "#c53030")
        key = "prot" if a["claims"] == "protein" else "drug"
        folds.append([f[key] for f in a["folds"]])

    fig, ax = plt.subplots(figsize=(max(6.5, 1.9 * len(labels)), 4.4))
    x = np.arange(len(labels))
    ax.bar(x, vals, 0.55, color=colours)
    # every fold as a dot, so the mean cannot hide a split that varies
    for i, fs in enumerate(folds):
        ax.scatter([i] * len(fs), fs, s=12, zorder=3,
                   color="black", alpha=0.55)
    ax.axhline(1.0, ls="--", lw=1, color="#2f855a")
    ax.annotate("what a cold-start split means", (-0.42, 1.05),
                ha="left", fontsize=8, color="#2f855a")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.0%}", (i, v + 0.03), ha="center", fontsize=9,
                    color=colours[i], fontweight="bold")
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("test pairs holding out an unseen entity\n"
                  "(the entity the directory name claims)")
    ax.set_title("Three of the four shipped cold-start fold sets are not cold",
                 fontsize=10)
    save(fig, "fig13_split_audit", fmts)


def _published():
    """Published numbers to compare against, with their verification state."""
    import csv
    path = HERE.parent / "Tables" / "published.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(
            line for line in fh if not line.startswith("#"))]
    for r in rows:
        r["value"] = float(r["value"])
        r["verified"] = r["verified"].strip().lower() in ("yes", "true", "1")
    return rows


def fig14_reproduction_gap(runs, fmts, protocol="full"):
    """Published figures against this repo's reproduction of the same code.

    The bar is what the paper reports; the point with error bars is what the
    released code produces on the files it ships, over every replicate. Where
    they disagree, the disagreement is the result.
    """
    pub = _published()
    if not pub:
        print("  fig14: published.csv not found")
        return
    unverified = [r for r in pub if not r["verified"]]
    if unverified:
        print(f"  fig14: WARNING - {len(unverified)} of {len(pub)} published "
              f"values are still marked verified=no in published.csv.")
        print("         Check each against the paper (value, metric AND "
              "balanced/unbalanced) before using this figure.")

    groups = []
    for r in pub:
        cells = _cells(runs, protocol, r["metric"], "dcgat_repro", SPLITS_ALL)
        agg = cells.get((r["dataset"], r["split"], r["balance"]))
        if not agg or not agg["n"]:
            continue
        groups.append((r, agg))
    if not groups:
        print("  fig14: no reproduced cells match published.csv yet")
        return

    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(groups)), 4.6))
    x = np.arange(len(groups))
    bars = ax.bar(x, [r["value"] for r, _ in groups], 0.5, color="#cbd5e0",
                  label="published")
    # a published "cold start" number measured on a folder that holds out no
    # unseen entity is a warm-start number; hatch it so the figure says so
    mislabelled = False
    for bar, (r, _) in zip(bars, groups):
        if _is_mislabelled(runs, (r["dataset"], r["split"], r["balance"])):
            bar.set_hatch("//")
            mislabelled = True
    ax.errorbar(x, [a["mean"] for _, a in groups],
                yerr=[a["std"] for _, a in groups], fmt="o", capsize=4,
                color="#2b6cb0", label="reproduced (this repo)", zorder=3)
    for i, (r, a) in enumerate(groups):
        d = a["mean"] - r["value"]
        ax.annotate(f"{d:+.3f}", (i, max(r["value"], a["mean"]) + 0.03),
                    ha="center", fontsize=8,
                    color="#2f855a" if d >= 0 else "#c53030")
    ax.set_xticks(x, [f"{PRETTY[r['dataset']]}\n"
                      f"{r['split'].replace('cold_', 'cold ')}\n"
                      f"{r['metric'].upper()}, {r['balance'][:5]}"
                      for r, _ in groups], fontsize=7)
    ax.set_ylabel(f"score ({protocol} protocol)")
    ax.set_ylim(0, 1.3)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    title = "Published against reproduced, same code and same fold files"
    if mislabelled:
        title += "\nhatched: published as cold start, measured warm"
    if unverified:
        title += "\n(published values not yet verified against the paper)"
    ax.set_title(title, fontsize=9.5)
    save(fig, f"fig14_reproduction_gap_{protocol}", fmts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="fig1 ... fig14")
    ap.add_argument("--format", default="png,pdf",
                    help="comma-separated: png,pdf,svg")
    args = ap.parse_args()
    fmts = [f.strip() for f in args.format.split(",") if f.strip()]

    runs = collect()
    if not runs:
        raise SystemExit("No run_*.json found. Train something first.")
    print(f"Loaded {len(runs)} runs")

    figs = {
        "fig1": lambda: [fig1_coldstart(runs, fmts, p) for p in ("full", "balanced")],
        "fig2": lambda: [fig2_ablation(runs, fmts, p) for p in ("full",)],
        "fig3": lambda: fig3_pr_curves(runs, fmts),
        "fig4": lambda: fig4_protocol_effect(runs, fmts),
        "fig5": lambda: fig5_prior_vs_auprc(runs, fmts),
        "fig6": lambda: fig6_roc_curves(runs, fmts),
        "fig7": lambda: fig7_training_curves(runs, fmts),
        "fig8": lambda: fig8_replicate_spread(runs, fmts),
        "fig9": lambda: [fig9_warmstart(runs, fmts, p) for p in ("full", "balanced")],
        "fig10": lambda: [fig10_spider(runs, fmts, p, sc)
                          for p in ("full", "balanced")
                          for sc in ("cold", "warm")],
        "fig11": lambda: [fig11_ablation_heatmap(runs, fmts, "full", m)
                          for m in ("auprc", "auroc")],
        "fig12": lambda: fig12_ablation_spider(runs, fmts),
        "fig13": lambda: fig13_split_audit(runs, fmts),
        "fig14": lambda: [fig14_reproduction_gap(runs, fmts, p)
                          for p in ("full", "balanced")],
    }
    for name, fn in figs.items():
        if args.only and args.only != name:
            continue
        print(f"{name}:")
        fn()
    print(f"\nFigures in {FIGDIR}")


if __name__ == "__main__":
    main()

