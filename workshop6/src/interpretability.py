"""Workshop 6 — Clinical Interpretability, Feature Attribution, and Failure Mode Analysis.

Provides gradient-based saliency (Input x Gradient) and Integrated Gradients over
the 64-D clinical representation, maps attributions to human-readable clinical
features, and extracts high-confidence failure modes (false positives / false negatives)
for clinical safety review.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


def compute_input_gradient_saliency(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute Input x Gradient feature attributions for each sample in X."""
    model.eval()
    x_t = torch.tensor(X, dtype=torch.float32, device=device, requires_grad=True)
    logits = model(x_t)
    logits.sum().backward()
    attr = (x_t.grad * x_t).detach().cpu().numpy()
    return attr


def compute_integrated_gradients(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    steps: int = 25,
) -> np.ndarray:
    """Compute Integrated Gradients attributions relative to a zero baseline."""
    model.eval()
    x_t = torch.tensor(X, dtype=torch.float32, device=device)
    baseline = torch.zeros_like(x_t)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=device).view(-1, 1, 1)
    interpolated = baseline.unsqueeze(0) + alphas * (x_t - baseline).unsqueeze(0)
    flat = interpolated.reshape(-1, x_t.shape[1]).clone().detach().requires_grad_(True)
    logits = model(flat)
    logits.sum().backward()
    grads = flat.grad.view(steps + 1, x_t.shape[0], x_t.shape[1])
    avg_grads = grads[:-1].mean(dim=0)
    ig = ((x_t - baseline) * avg_grads).detach().cpu().numpy()
    return ig


def extract_interpretability_cases(
    attributions: np.ndarray,
    feature_names: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    n_cases: int = 15,
    top_k_features: int = 5,
) -> dict[str, Any]:
    """Build qualitative case studies and identify high-confidence failure modes."""
    n = min(len(y_true), len(attributions))
    y_true = y_true[:n]
    y_prob = y_prob[:n]
    y_pred = (y_prob >= 0.5).astype(int)

    def _summarize_row(idx: int) -> dict[str, Any]:
        row_attr = attributions[idx]
        top_idx = np.argsort(np.abs(row_attr))[::-1][:top_k_features]
        top_feats = [
            {"feature": feature_names[j], "attribution": round(float(row_attr[j]), 4)}
            for j in top_idx
        ]
        meta = meta_df.iloc[idx]
        return {
            "sample_index": int(idx),
            "drugName": str(meta["drugName"]),
            "condition": str(meta["condition"]),
            "rating": float(meta["rating"]),
            "y_true": int(y_true[idx]),
            "y_prob": round(float(y_prob[idx]), 4),
            "y_pred": int(y_pred[idx]),
            "review_snippet": str(meta["review"])[:200],
            "top_attributions": top_feats,
        }

    # Select representative test cases (diverse indices)
    step = max(1, n // n_cases)
    case_indices = list(range(0, n, step))[:n_cases]
    cases = [_summarize_row(i) for i in case_indices]

    # Failure modes: highest-confidence FP and FN
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
    fp_sorted = fp_idx[np.argsort(-y_prob[fp_idx])][:3] if len(fp_idx) > 0 else []
    fn_sorted = fn_idx[np.argsort(y_prob[fn_idx])][:3] if len(fn_idx) > 0 else []

    failure_modes = {
        "high_confidence_false_positives": [_summarize_row(int(i)) for i in fp_sorted],
        "high_confidence_false_negatives": [_summarize_row(int(i)) for i in fn_sorted],
    }

    mean_abs = np.abs(attributions).mean(axis=0)
    top_global_idx = np.argsort(mean_abs)[::-1][:15]
    global_importance = [
        {"feature": feature_names[j], "mean_abs_attribution": round(float(mean_abs[j]), 5)}
        for j in top_global_idx
    ]

    return {
        "global_feature_importance": global_importance,
        "qualitative_cases": cases,
        "failure_modes": failure_modes,
    }


def plot_global_feature_attribution(
    attributions: np.ndarray,
    feature_names: list[str],
    out_path: Path,
    top_n: int = 15,
) -> None:
    """Save a horizontal bar chart of top mean |attribution| clinical features."""
    mean_abs = np.abs(attributions).mean(axis=0)
    idx = np.argsort(mean_abs)[-top_n:]
    names = [feature_names[i] for i in idx]
    vals = mean_abs[idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, vals, color="#2b6cb0")
    ax.set_xlabel("Mean |Integrated Gradients Attribution|")
    ax.set_title("Workshop 6 — Top Clinical Feature Attributions (UCI Drug Review)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
