"""
OPS-focused evaluation metrics for a fraud detection system.

Key metrics that matter in production:
  - precision@k    : among top-k alerts, what fraction are real fraud?
  - recall@budget  : at a fixed alert budget, what fraction of fraud is caught?
  - ROC-AUC        : overall discrimination
  - PR-AUC         : better for imbalanced; area under precision-recall curve
  - FP-reduction   : vs rules baseline at same recall level
  - Cost-sensitive metrics at swept thresholds
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask: True for the k highest-scored transactions."""
    n = len(scores)
    if n == 0 or k <= 0:
        return np.zeros(n, dtype=bool)
    k = min(int(k), n)
    idx = np.argpartition(scores, -k)[-k:]
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    mask = _top_k_mask(scores, k)
    if mask.sum() == 0:
        return 0.0
    return y_true[mask].mean()


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    total_fraud = y_true.sum()
    if total_fraud == 0:
        return 0.0
    mask = _top_k_mask(scores, k)
    return y_true[mask].sum() / total_fraud


def recall_at_alert_budget(
    y_true: np.ndarray,
    scores: np.ndarray,
    budget_pct: float = 0.05,
) -> float:
    """Recall when we can only review `budget_pct` fraction of all transactions."""
    k = max(1, int(len(y_true) * budget_pct))
    return recall_at_k(y_true, scores, k)


def fp_reduction_at_recall(
    y_true: np.ndarray,
    baseline_scores: np.ndarray,
    model_scores: np.ndarray,
    target_recall: float = 0.80,
) -> dict:
    """
    At the same recall level, how many fewer FPs does the model generate?
    Returns a dict with baseline_fp, model_fp, reduction_pct.
    """
    def fp_at_recall(scores, target_recall):
        thresholds = np.linspace(scores.min(), scores.max(), 500)
        best_fp = None
        for t in sorted(thresholds, reverse=True):
            pred = (scores >= t).astype(int)
            tp = ((pred == 1) & (y_true == 1)).sum()
            fp = ((pred == 1) & (y_true == 0)).sum()
            rec = tp / max(1, y_true.sum())
            if rec >= target_recall:
                best_fp = fp
                break
        return best_fp if best_fp is not None else fp

    base_fp  = fp_at_recall(baseline_scores, target_recall)
    model_fp = fp_at_recall(model_scores,    target_recall)
    if base_fp == 0:
        reduction_pct = 0.0
    else:
        reduction_pct = round((base_fp - model_fp) / base_fp * 100, 2)

    return {
        "baseline_fp_at_recall":  int(base_fp),
        "model_fp_at_recall":     int(model_fp),
        "fp_reduction_pct":       reduction_pct,
        "target_recall":          target_recall,
    }


def threshold_sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: Sequence[float] | None = None,
    fp_cost: float = 1.0,
    fn_cost: float = 50.0,
) -> pd.DataFrame:
    """
    Sweep decision thresholds; compute precision, recall, FPR, cost per txn.
    Returns DataFrame sorted by threshold.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 100)

    rows = []
    n_fraud = y_true.sum()
    for t in thresholds:
        pred = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        prec  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec   = tp / n_fraud if n_fraud > 0 else 0.0
        fpr   = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        cost  = (fp * fp_cost + fn * fn_cost) / len(y_true)
        f1    = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({
            "threshold":  round(float(t), 4),
            "precision":  round(prec, 4),
            "recall":     round(rec,  4),
            "fpr":        round(fpr,  4),
            "f1":         round(f1,   4),
            "cost_per_txn": round(cost, 6),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Full eval bundle
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    model_name:    str
    roc_auc:       float
    pr_auc:        float
    precision_100: float
    precision_500: float
    recall_100:    float
    recall_500:    float
    recall_budget_1pct:  float
    recall_budget_5pct:  float
    fp_reduction:  dict = field(default_factory=dict)
    optimal_threshold: float = 0.5
    optimal_cost:      float = float("inf")

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(d.pop("fp_reduction", {}))
        return d


def evaluate(
    model_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    baseline_scores: np.ndarray | None = None,
    fp_cost: float = 1.0,
    fn_cost: float = 50.0,
) -> tuple[EvalResult, pd.DataFrame]:
    """
    Full evaluation: returns (EvalResult, threshold_sweep_df).
    """
    roc_auc = roc_auc_score(y_true, scores)
    pr_auc  = average_precision_score(y_true, scores)

    p100 = precision_at_k(y_true, scores, 100)
    p500 = precision_at_k(y_true, scores, 500)
    r100 = recall_at_k(y_true, scores, 100)
    r500 = recall_at_k(y_true, scores, 500)
    rb1  = recall_at_alert_budget(y_true, scores, 0.01)
    rb5  = recall_at_alert_budget(y_true, scores, 0.05)

    fp_red = {}
    if baseline_scores is not None:
        fp_red = fp_reduction_at_recall(y_true, baseline_scores, scores, 0.80)

    sweep_df = threshold_sweep(y_true, scores, fp_cost=fp_cost, fn_cost=fn_cost)
    best_row = sweep_df.loc[sweep_df["cost_per_txn"].idxmin()]
    opt_t  = float(best_row["threshold"])
    opt_c  = float(best_row["cost_per_txn"])

    result = EvalResult(
        model_name=model_name,
        roc_auc=round(roc_auc, 4),
        pr_auc=round(pr_auc, 4),
        precision_100=round(p100, 4),
        precision_500=round(p500, 4),
        recall_100=round(r100, 4),
        recall_500=round(r500, 4),
        recall_budget_1pct=round(rb1, 4),
        recall_budget_5pct=round(rb5, 4),
        fp_reduction=fp_red,
        optimal_threshold=round(opt_t, 4),
        optimal_cost=round(opt_c, 6),
    )
    return result, sweep_df
