"""Workshop 6 — Clinical Evaluation Metrics, Threshold Analysis, and Subgroup Fairness.

Implements medical-grade evaluation beyond standard accuracy/AUC-ROC:
  - Sensitivity (Recall), Specificity, PPV (Precision), NPV, Balanced Accuracy, F1
  - Calibration (Brier Score, Expected Calibration Error)
  - Decision Curve Analysis (Net Benefit across clinical thresholds)
  - Subgroup Fairness Audit across medical conditions / cohorts
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            acc_bin = float(y_true[mask].mean())
            conf_bin = float(y_prob[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute sensitivity, specificity, PPV, NPV, AUC-ROC, PR-AUC, and calibration."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    balanced_acc = 0.5 * (sensitivity + specificity)

    has_both = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float(y_true.mean())

    n = len(y_true)
    net_benefit = 0.0
    if n > 0 and 0.0 < threshold < 1.0:
        net_benefit = (tp / n) - (fp / n) * (threshold / (1.0 - threshold))

    return {
        "threshold": round(float(threshold), 3),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "balanced_accuracy": round(float(balanced_acc), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(compute_ece(y_true, y_prob), 4),
        "net_benefit": round(float(net_benefit), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate clinical operating points across a range of decision thresholds."""
    if thresholds is None:
        thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rows = [compute_clinical_metrics(y_true, y_prob, threshold=float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def subgroup_fairness_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: pd.Series | np.ndarray,
    threshold: float = 0.5,
    top_n: int = 10,
    min_count: int = 50,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Audit sensitivity, specificity, PPV, NPV, and AUC-ROC across clinical subgroups."""
    grp_series = pd.Series(groups).reset_index(drop=True)
    counts = grp_series.value_counts()
    eligible = counts[counts >= min_count].head(top_n).index.tolist()

    rows = []
    for g in eligible:
        mask = (grp_series == g).to_numpy()
        m = compute_clinical_metrics(y_true[mask], y_prob[mask], threshold=threshold)
        m["subgroup"] = str(g)
        m["n_samples"] = int(mask.sum())
        m["prevalence"] = round(float(y_true[mask].mean()), 4)
        rows.append(m)

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {"sensitivity_gap": 0.0, "specificity_gap": 0.0, "roc_auc_gap": 0.0}

    summary = {
        "sensitivity_gap": round(float(df["sensitivity"].max() - df["sensitivity"].min()), 4),
        "specificity_gap": round(float(df["specificity"].max() - df["specificity"].min()), 4),
        "roc_auc_gap": round(float(df["roc_auc"].max() - df["roc_auc"].min()), 4),
    }
    return df, summary
