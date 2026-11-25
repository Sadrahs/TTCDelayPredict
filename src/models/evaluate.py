"""Metrics for the delay models, reported overall and per mode.

Bus routes make up 91% of route-hours, so a pooled score mostly describes buses. Every
metric is also computed separately for bus, streetcar, and subway.
"""

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)

MODES = ["bus", "streetcar", "subway"]


# --- Task A: will a delay happen? ---------------------------------------------------------

def best_f1_threshold(y, score):
    """Probability cut-off that maximizes F1 (chosen on validation data, never on test)."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    # The last precision/recall pair has no threshold; it is the "predict nothing" point.
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def mode_thresholds(modes, y, score):
    """One F1-optimal threshold per mode, since delay base rates differ by 3% to 21%."""
    modes, y, score = np.asarray(modes), np.asarray(y), np.asarray(score)
    return {m: best_f1_threshold(y[modes == m], score[modes == m]) for m in MODES
            if (modes == m).any()}


def apply_thresholds(modes, score, thresholds):
    """Predicted labels, using each row's mode threshold."""
    cutoffs = np.array([thresholds[m] for m in np.asarray(modes)])
    return np.asarray(score) >= cutoffs


def classification_metrics(y, score, pred=None):
    """Ranking (ROC-AUC, PR-AUC), calibration (Brier), and, given labels, precision/recall/F1.

    PR-AUC is the headline metric: with few positives, ROC-AUC looks good even for weak models,
    while PR-AUC is compared against the positive rate (a random model's PR-AUC).
    """
    y, score = np.asarray(y), np.asarray(score)
    out = {"n": int(len(y)), "positive_rate": float(y.mean()),
           "roc_auc": float(roc_auc_score(y, score)),
           "pr_auc": float(average_precision_score(y, score)),
           "brier": float(brier_score_loss(y, np.clip(score, 0, 1))),
           "mean_score": float(score.mean())}
    if pred is not None:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0)
        out.update(precision=float(precision), recall=float(recall), f1=float(f1))
    return out


def evaluate_classifier(modes, y, score, thresholds=None):
    """Metrics for all rows and for each mode. Labels use the per-mode thresholds."""
    modes, y, score = np.asarray(modes), np.asarray(y), np.asarray(score)
    pred = apply_thresholds(modes, score, thresholds) if thresholds else None
    out = {"all": classification_metrics(y, score, pred)}
    for m in MODES:
        rows = modes == m
        if rows.any():
            out[m] = classification_metrics(y[rows], score[rows],
                                            None if pred is None else pred[rows])
    return out


# --- Task B: how many minutes? ------------------------------------------------------------

def regression_metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    error = pred - y
    return {"n": int(len(y)), "mae": float(np.abs(error).mean()),
            "median_ae": float(np.median(np.abs(error))),
            "bias": float(error.mean()),  # positive = over-predicts on average
            "within_5_min": float((np.abs(error) <= 5).mean())}


def evaluate_regressor(modes, y, pred):
    modes, y, pred = np.asarray(modes), np.asarray(y), np.asarray(pred)
    out = {"all": regression_metrics(y, pred)}
    for m in MODES:
        rows = modes == m
        if rows.any():
            out[m] = regression_metrics(y[rows], pred[rows])
    return out
