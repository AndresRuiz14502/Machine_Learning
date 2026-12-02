"""Workshop 6 — Clinical Evaluation Metrics, Operating Thresholds, and Subgroup Fairness.

Implements clinical decision-support evaluation beyond aggregate accuracy/ROC-AUC:
  - Sensitivity (Recall), Specificity, PPV (Precision), NPV, Balanced Accuracy, F1, Cohen's kappa
  - Probability Calibration (Brier Score, Expected Calibration Error, reliability curve bins)
  - Decision Curve Analysis (Net Benefit across clinical risk thresholds)
  - Validation-selected Clinical Operating Points (High-Sensitivity Screening, Youden Optimal,
    High-Specificity Confirmation) evaluated without test leakage
  - Hidden-Stratification & Subgroup Fairness Audit across major and rare (<50 cases) conditions
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def calibration_curve_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return bin-level mean predicted probability vs. empirical event prevalence."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            rows.append(
                {
                    "bin_center": round(0.5 * (lo + hi), 3),
                    "mean_pred": round(float(y_prob[mask].mean()), 4),
                    "empirical_pos": round(float(y_true[mask].mean()), 4),
                    "count": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute comprehensive clinical classification, calibration, and net-benefit metrics."""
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
    kappa = float(cohen_kappa_score(y_true, y_pred)) if has_both else 0.0

    n = len(y_true)
    net_benefit = 0.0
    treat_all_nb = 0.0
    if n > 0 and 0.0 < threshold < 1.0:
        odds = threshold / (1.0 - threshold)
        net_benefit = (tp / n) - (fp / n) * odds
        prevalence = float(y_true.mean())
        treat_all_nb = prevalence - (1.0 - prevalence) * odds

    return {
        "threshold": round(float(threshold), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "balanced_accuracy": round(float(balanced_acc), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "cohen_kappa": round(float(kappa), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))), 4),
        "ece": round(compute_ece(y_true, y_prob), 4),
        "net_benefit": round(float(net_benefit), 4),
        "treat_all_net_benefit": round(float(treat_all_nb), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def bootstrap_clinical_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% percentile bootstrap confidence intervals for headline clinical metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ("roc_auc", "sensitivity", "specificity", "ppv", "npv", "f1")
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y_true[idx], y_prob[idx]
        if len(np.unique(yb)) < 2:
            continue
        pred = (pb >= threshold).astype(np.int64)
        tp = float(((yb == 1) & (pred == 1)).sum())
        tn = float(((yb == 0) & (pred == 0)).sum())
        fp = float(((yb == 0) & (pred == 1)).sum())
        fn = float(((yb == 1) & (pred == 0)).sum())
        sens = tp / max(tp + fn, 1.0)
        spec = tn / max(tn + fp, 1.0)
        ppv = tp / max(tp + fp, 1.0)
        npv = tn / max(tn + fn, 1.0)
        f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
        samples["roc_auc"].append(float(roc_auc_score(yb, pb)))
        samples["sensitivity"].append(sens)
        samples["specificity"].append(spec)
        samples["ppv"].append(ppv)
        samples["npv"].append(npv)
        samples["f1"].append(f1)

    out: dict[str, list[float]] = {}
    for k in keys:
        arr = np.asarray(samples[k], dtype=np.float64)
        out[k] = [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
    return out


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate clinical metrics across decision thresholds in (0, 1)."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.10, 0.90, 17), 2)
    rows = [compute_clinical_metrics(y_true, y_prob, threshold=float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def select_clinical_operating_points(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    target_sensitivity: float = 0.90,
    target_specificity: float = 0.90,
) -> dict[str, dict[str, Any]]:
    """Select clinical thresholds strictly on validation and evaluate them on held-out test."""
    grid = np.linspace(0.05, 0.95, 181)
    val_rows = [compute_clinical_metrics(y_val, p_val, threshold=float(t)) for t in grid]

    # 1. High-sensitivity screening threshold (highest threshold achieving val sensitivity >= target)
    sens_candidates = [r for r in val_rows if float(r["sensitivity"]) >= target_sensitivity]
    t_sens = (
        max(sens_candidates, key=lambda r: float(r["specificity"]))["threshold"]
        if sens_candidates
        else max(val_rows, key=lambda r: float(r["sensitivity"]))["threshold"]
    )

    # 2. Youden's J optimal balance: max(Sensitivity + Specificity - 1)
    t_youden = max(val_rows, key=lambda r: float(r["sensitivity"]) + float(r["specificity"]))["threshold"]

    # 3. High-specificity confirmation threshold (lowest threshold achieving val specificity >= target)
    spec_candidates = [r for r in val_rows if float(r["specificity"]) >= target_specificity]
    t_spec = (
        max(spec_candidates, key=lambda r: float(r["sensitivity"]))["threshold"]
        if spec_candidates
        else max(val_rows, key=lambda r: float(r["specificity"]))["threshold"]
    )

    points = {
        "high_sensitivity_screening": float(t_sens),
        "youden_balanced": float(t_youden),
        "standard_050": 0.50,
        "high_specificity_confirmation": float(t_spec),
    }
    return {name: compute_clinical_metrics(y_test, p_test, threshold=thr) for name, thr in points.items()}


def subgroup_fairness_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    conditions: pd.Series | np.ndarray,
    years: pd.Series | np.ndarray | None = None,
    threshold: float = 0.5,
    top_n: int = 8,
    rare_max_support: int = 50,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Audit hidden stratification across major conditions, rare diseases (<50 cases), and eras."""
    cond_s = pd.Series(conditions).reset_index(drop=True).astype(str)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    counts = cond_s[cond_s != "Unknown"].value_counts()
    major_conds = counts[counts >= rare_max_support].head(top_n).index.tolist()
    rare_conds = set(counts[counts < rare_max_support].index.tolist())

    rows: list[dict[str, Any]] = []
    for cond in major_conds:
        mask = (cond_s == cond).to_numpy()
        if mask.sum() < 20 or len(np.unique(y_true[mask])) < 2:
            continue
        m = compute_clinical_metrics(y_true[mask], y_prob[mask], threshold=threshold)
        m["subgroup"] = cond
        m["cohort_type"] = "Major Condition"
        m["n_samples"] = int(mask.sum())
        m["prevalence"] = round(float(y_true[mask].mean()), 4)
        rows.append(m)

    rare_mask = cond_s.isin(rare_conds).to_numpy()
    if rare_mask.sum() >= 20 and len(np.unique(y_true[rare_mask])) >= 2:
        m_rare = compute_clinical_metrics(y_true[rare_mask], y_prob[rare_mask], threshold=threshold)
        m_rare["subgroup"] = f"Rare Conditions (<{rare_max_support} reviews)"
        m_rare["cohort_type"] = "Rare Disease Cohort"
        m_rare["n_samples"] = int(rare_mask.sum())
        m_rare["prevalence"] = round(float(y_true[rare_mask].mean()), 4)
        rows.append(m_rare)

    if years is not None:
        yr_s = pd.Series(years).reset_index(drop=True).astype(int)
        for label, mask in (
            ("Earlier Cohort (<=2014)", (yr_s <= 2014).to_numpy()),
            ("Recent Cohort (2015-2017)", (yr_s >= 2015).to_numpy()),
        ):
            if mask.sum() >= 30 and len(np.unique(y_true[mask])) >= 2:
                mt = compute_clinical_metrics(y_true[mask], y_prob[mask], threshold=threshold)
                mt["subgroup"] = label
                mt["cohort_type"] = "Temporal Cohort"
                mt["n_samples"] = int(mask.sum())
                mt["prevalence"] = round(float(y_true[mask].mean()), 4)
                rows.append(mt)

    df = pd.DataFrame(rows)
    if df.empty:
        return df, {"sensitivity_gap": 0.0, "specificity_gap": 0.0, "roc_auc_gap": 0.0, "ppv_gap": 0.0}

    cond_df = df[df["cohort_type"].isin(["Major Condition", "Rare Disease Cohort"])]
    target_df = cond_df if len(cond_df) >= 2 else df
    summary = {
        "sensitivity_gap": round(float(target_df["sensitivity"].max() - target_df["sensitivity"].min()), 4),
        "specificity_gap": round(float(target_df["specificity"].max() - target_df["specificity"].min()), 4),
        "roc_auc_gap": round(float(target_df["roc_auc"].max() - target_df["roc_auc"].min()), 4),
        "ppv_gap": round(float(target_df["ppv"].max() - target_df["ppv"].min()), 4),
        "worst_sensitivity_subgroup": str(target_df.loc[target_df["sensitivity"].idxmin(), "subgroup"]),
        "worst_auc_subgroup": str(target_df.loc[target_df["roc_auc"].idxmin(), "subgroup"]),
    }
    return df, summary
