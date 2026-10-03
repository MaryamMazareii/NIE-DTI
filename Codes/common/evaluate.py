"""Dual-protocol evaluation.

Published Davis/BindingDB AUPR values span roughly 0.71 to 0.99, and most of
that spread is protocol, not model quality:

  * DeepDTA-lineage papers score the full test set at its natural positive
    prior (Davis: ~7.2%), where a random classifier gets AUPR ~= 0.072;
  * MINDG undersamples negatives to balance, where a random classifier gets
    AUPR ~= 0.5;
  * DCGAT-DTI reports "balanced" (1:1) and "unbalanced" (1:10) splits.

Numbers from these three settings are not comparable, and AUPR - unlike
AUROC - moves with the prior. So every result this project reports carries
its prior, and every model is scored under *both* protocols:

  full     - the test set exactly as the fold file defines it
  balanced - negatives subsampled to 1:1, averaged over `n_repeats` draws so
             the number does not depend on one lucky subsample

Report both. Compare each against baselines measured the same way. Never put
a balanced number in the same column as an imbalanced one.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score)


def _safe_auroc(y, s):
    if len(np.unique(y)) < 2:
        return float('nan')
    return float(roc_auc_score(y, s))


def _safe_auprc(y, s):
    if len(np.unique(y)) < 2:
        return float('nan')
    return float(average_precision_score(y, s))


def best_f1(y, s):
    """F1 at the threshold that maximises it, plus that threshold."""
    if len(np.unique(y)) < 2:
        return float('nan'), 0.5
    prec, rec, thr = precision_recall_curve(y, s)
    # precision_recall_curve returns one more prec/rec point than thresholds
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    if len(f1) == 0:
        return float('nan'), 0.5
    i = int(np.nanargmax(f1))
    return float(f1[i]), float(thr[i])


def threshold_metrics(y, s, thr):
    """Everything that depends on the operating threshold.

    Reported alongside AUROC/AUPRC because DTI papers quote different subsets
    of these; having them all saved means the comparison table can be
    assembled later without retraining. MCC is included because it is the
    threshold metric least distorted by class imbalance, which matters at the
    7-12% priors these splits produce.
    """
    y = np.asarray(y).astype(int)
    pred = (np.asarray(s, dtype=float) >= float(thr)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "precision": float(prec),
        "recall": float(rec),
        "specificity": float(spec),
        "balanced_accuracy": float((rec + spec) / 2),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1
               or len(np.unique(y)) > 1 else 0.0,
    }


def evaluate_full(y, s, threshold=None):
    """Metrics on the test set exactly as given.

    `threshold` should come from the VALIDATION set. Picking the F1-optimal
    threshold on the test set itself inflates F1 - it fits one free parameter
    to the data being scored. AUROC and AUPRC are threshold-free and therefore
    unaffected, which is why they are the headline metrics; F1 is reported for
    comparability with papers that quote it, and is only trustworthy when the
    threshold was chosen elsewhere. If None, falls back to test-tuned and the
    returned dict is flagged `threshold_source="test (optimistic)"`.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    prior = float(y.mean()) if len(y) else float('nan')
    if threshold is None:
        f1, thr = best_f1(y, s)
        src = "test (optimistic)"
    else:
        thr = float(threshold)
        pred = (s >= thr).astype(int)
        f1 = float(f1_score(y, pred, zero_division=0))
        src = "validation"
    out = {
        "protocol": "full",
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "prior": prior,
        "random_auprc": prior,
        "auroc": _safe_auroc(y, s),
        "auprc": _safe_auprc(y, s),
        "threshold": thr,
        "threshold_source": src,
    }
    out.update(threshold_metrics(y, s, thr))
    out["f1"] = f1 if threshold is None else out["f1"]
    return out


def evaluate_balanced(y, s, n_repeats: int = 20, seed: int = 0,
                      threshold=None):
    """Metrics after undersampling negatives to 1:1 (MINDG-style protocol).

    Averaged over `n_repeats` independent subsamples; the std across draws is
    reported so the subsampling noise is visible rather than hidden.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)

    if len(pos) == 0 or len(neg) == 0:
        return {"protocol": "balanced", "n": 0, "n_pos": 0, "prior": 0.5,
                "random_auprc": 0.5, "auroc": float('nan'),
                "auprc": float('nan'), "auprc_std": float('nan'),
                "f1": float('nan'), "threshold": 0.5, "n_repeats": 0}

    k = min(len(pos), len(neg))
    rng = np.random.default_rng(seed)
    aurocs, auprcs, f1s, thrs, tm = [], [], [], [], []
    for _ in range(n_repeats):
        p = rng.choice(pos, k, replace=False)
        n = rng.choice(neg, k, replace=False)
        idx = np.concatenate([p, n])
        yy, ss = y[idx], s[idx]
        aurocs.append(_safe_auroc(yy, ss))
        auprcs.append(_safe_auprc(yy, ss))
        if threshold is None:
            f1v, thr = best_f1(yy, ss)
        else:
            thr = float(threshold)
            f1v = float(f1_score(yy, (ss >= thr).astype(int), zero_division=0))
        f1s.append(f1v)
        thrs.append(thr)
        tm.append(threshold_metrics(yy, ss, thr))

    return {
        "protocol": "balanced",
        "n": int(2 * k),
        "n_pos": int(k),
        "prior": 0.5,
        "random_auprc": 0.5,
        "auroc": float(np.nanmean(aurocs)),
        "auprc": float(np.nanmean(auprcs)),
        "auprc_std": float(np.nanstd(auprcs)),
        "f1": float(np.nanmean(f1s)),
        "threshold": float(np.nanmean(thrs)),
        "threshold_source": ("test (optimistic)" if threshold is None
                             else "validation"),
        "n_repeats": int(n_repeats),
        **{k: float(np.mean([d[k] for d in tm])) for k in tm[0]},
    }


def evaluate_both(y, s, n_repeats: int = 20, seed: int = 0, threshold=None):
    """Both protocols in one dict, keyed by protocol name.

    Pass `threshold` from the validation set (see `tune_threshold`).
    """
    return {
        "full": evaluate_full(y, s, threshold=threshold),
        "balanced": evaluate_balanced(y, s, n_repeats=n_repeats, seed=seed,
                                      threshold=threshold),
    }


def tune_threshold(y_val, s_val):
    """F1-optimal threshold on the validation set, for use on test."""
    _, thr = best_f1(np.asarray(y_val).astype(int),
                     np.asarray(s_val, dtype=float))
    return thr


def lift(metrics: dict) -> float:
    """AUPRC divided by the random baseline for that prior.

    Useful sanity check when comparing across protocols: an AUPRC of 0.70 at a
    7% prior is a ~9.7x lift, while 0.94 at a 50% prior is ~1.9x. Never put
    lift in the main table - it is a diagnostic, not a reported metric.
    """
    r = metrics.get("random_auprc")
    a = metrics.get("auprc")
    if not r or a is None or np.isnan(a):
        return float('nan')
    return float(a / r)
