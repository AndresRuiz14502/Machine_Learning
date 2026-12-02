"""Workshop 6 — Clinical Interpretability, Token Saliency, and Failure Mode Analysis.

Provides clinical-grade explainability across both structured 64-D features and patient text:
  - Input x Gradient saliency and Integrated Gradients (with completeness axiom check)
  - Analytical SVD backprojection (`ig_svd / sigma_svd @ V_svd`) onto active TF-IDF clinical
    words and bigrams inside each patient review
  - Qualitative audit of 15 clinical test cases and 5 categorized clinical failure modes
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from torch import nn


def _forward_logits(
    model: nn.Module,
    x: torch.Tensor,
    drug_idx: torch.Tensor | None = None,
    cond_idx: torch.Tensor | None = None,
    is_hybrid: bool = False,
) -> torch.Tensor:
    if is_hybrid and drug_idx is not None and cond_idx is not None:
        return model(x, drug_idx, cond_idx)
    return model(x)


def compute_input_gradient_saliency(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    drug_idx: np.ndarray | None = None,
    cond_idx: np.ndarray | None = None,
    is_hybrid: bool = False,
) -> np.ndarray:
    """Compute Input x Gradient feature attributions for clinical vectors X."""
    model.eval()
    x_t = torch.tensor(X, dtype=torch.float32, device=device, requires_grad=True)
    d_t = torch.tensor(drug_idx, dtype=torch.long, device=device) if (is_hybrid and drug_idx is not None) else None
    c_t = torch.tensor(cond_idx, dtype=torch.long, device=device) if (is_hybrid and cond_idx is not None) else None
    logits = _forward_logits(model, x_t, d_t, c_t, is_hybrid=is_hybrid)
    logits.sum().backward()
    return (x_t.grad * x_t).detach().cpu().numpy()


def compute_integrated_gradients(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    drug_idx: np.ndarray | None = None,
    cond_idx: np.ndarray | None = None,
    is_hybrid: bool = False,
    steps: int = 50,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute Integrated Gradients attributions relative to the population-mean baseline (0)."""
    model.eval()
    n = len(X)
    out = np.zeros_like(X, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x_t = torch.tensor(X[start:end], dtype=torch.float32, device=device)
        bs = x_t.size(0)
        baseline = torch.zeros_like(x_t)
        # Midpoint Riemann rule gives exact completeness to O(1/steps^2)
        alphas = ((torch.arange(steps, dtype=torch.float32, device=device) + 0.5) / float(steps)).view(-1, 1, 1)
        interp = (baseline.unsqueeze(0) + alphas * (x_t - baseline).unsqueeze(0)).reshape(-1, x_t.size(1))
        interp = interp.clone().detach().requires_grad_(True)

        if is_hybrid and drug_idx is not None and cond_idx is not None:
            d_t = torch.tensor(drug_idx[start:end], dtype=torch.long, device=device).unsqueeze(0).expand(steps, bs).reshape(-1)
            c_t = torch.tensor(cond_idx[start:end], dtype=torch.long, device=device).unsqueeze(0).expand(steps, bs).reshape(-1)
            logits = model(interp, d_t, c_t)
        else:
            logits = model(interp)

        logits.sum().backward()
        avg_grads = interp.grad.view(steps, bs, x_t.size(1)).mean(dim=0)
        out[start:end] = ((x_t - baseline) * avg_grads).detach().cpu().numpy()

    return out


@torch.no_grad()
def verify_ig_completeness(
    model: nn.Module,
    X: np.ndarray,
    ig_attributions: np.ndarray,
    device: torch.device,
    drug_idx: np.ndarray | None = None,
    cond_idx: np.ndarray | None = None,
    is_hybrid: bool = False,
) -> float:
    """Return mean absolute completeness residual |sum_j IG_j - (f(x) - f(0))|."""
    model.eval()
    x_t = torch.tensor(X, dtype=torch.float32, device=device)
    z_t = torch.zeros_like(x_t)
    d_t = torch.tensor(drug_idx, dtype=torch.long, device=device) if (is_hybrid and drug_idx is not None) else None
    c_t = torch.tensor(cond_idx, dtype=torch.long, device=device) if (is_hybrid and cond_idx is not None) else None

    fx = _forward_logits(model, x_t, d_t, c_t, is_hybrid=is_hybrid).cpu().numpy()
    f0 = _forward_logits(model, z_t, d_t, c_t, is_hybrid=is_hybrid).cpu().numpy()
    ig_sum = ig_attributions.sum(axis=1)
    return float(np.mean(np.abs(ig_sum - (fx - f0))))


def backproject_review_token_saliency(
    model: nn.Module,
    x_row: np.ndarray,
    review_text: str,
    vectorizer: TfidfVectorizer,
    svd: TruncatedSVD,
    scaler: StandardScaler,
    device: torch.device,
    drug_id: int | None = None,
    cond_id: int | None = None,
    is_hybrid: bool = False,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Backproject model logit gradients from 48-D SVD space onto active patient n-grams."""
    model.eval()
    x_t = torch.tensor(x_row[None, :], dtype=torch.float32, device=device, requires_grad=True)
    d_t = torch.tensor([int(drug_id)], dtype=torch.long, device=device) if (is_hybrid and drug_id is not None) else None
    c_t = torch.tensor([int(cond_id)], dtype=torch.long, device=device) if (is_hybrid and cond_id is not None) else None
    logit = _forward_logits(model, x_t, d_t, c_t, is_hybrid=is_hybrid)
    logit.sum().backward()

    n_svd = svd.components_.shape[0]
    grad_std = x_t.grad[0, :n_svd].detach().cpu().numpy()
    scale_svd = np.where(scaler.scale_[:n_svd] < 1e-8, 1.0, scaler.scale_[:n_svd])
    grad_raw_svd = grad_std / scale_svd  # d(logit) / d(z_svd)

    tfidf_vec = vectorizer.transform([str(review_text)])
    if tfidf_vec.nnz == 0:
        return []

    active_cols = tfidf_vec.indices
    active_vals = tfidf_vec.data
    vocab_names = vectorizer.get_feature_names_out()

    # Chain rule: d(logit)/d(tfidf_w) * tfidf_w = (grad_raw_svd @ V[:, w]) * tfidf_w
    token_weights = (grad_raw_svd @ svd.components_[:, active_cols]) * active_vals
    order = np.argsort(np.abs(token_weights))[::-1][:top_k]
    return [
        {
            "token": str(vocab_names[active_cols[idx]]),
            "saliency": round(float(token_weights[idx]), 4),
        }
        for idx in order
    ]


def extract_interpretability_cases(
    model: nn.Module,
    X: np.ndarray,
    attributions: np.ndarray,
    feature_names: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    svd: TruncatedSVD,
    scaler: StandardScaler,
    device: torch.device,
    drug_idx: np.ndarray | None = None,
    cond_idx: np.ndarray | None = None,
    is_hybrid: bool = False,
    n_cases: int = 15,
    top_k_features: int = 5,
    condition_support: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate 15 qualitative clinical cases + 5 structured clinical failure modes.

    `condition_support` gives the training-set review count of each row's condition so the
    rare-condition failure mode uses true training rarity rather than subset frequency.
    """
    n = min(len(y_true), len(attributions), len(X))
    y_true = y_true[:n]
    y_prob = y_prob[:n]
    y_pred = (y_prob >= 0.5).astype(int)

    def _summarize_case(idx: int) -> dict[str, Any]:
        row_attr = attributions[idx]
        top_idx = np.argsort(np.abs(row_attr))[::-1][:top_k_features]
        top_feats = [
            {"feature": feature_names[j], "attribution": round(float(row_attr[j]), 4)}
            for j in top_idx
        ]
        meta = meta_df.iloc[idx]
        tokens = backproject_review_token_saliency(
            model=model,
            x_row=X[idx],
            review_text=str(meta["review"]),
            vectorizer=vectorizer,
            svd=svd,
            scaler=scaler,
            device=device,
            drug_id=int(drug_idx[idx]) if drug_idx is not None else None,
            cond_id=int(cond_idx[idx]) if cond_idx is not None else None,
            is_hybrid=is_hybrid,
            top_k=6,
        )
        return {
            "sample_index": int(idx),
            "drugName": str(meta["drugName"]),
            "condition": str(meta["condition"]),
            "rating": float(meta["rating"]),
            "y_true": int(y_true[idx]),
            "y_prob": round(float(y_prob[idx]), 4),
            "y_pred": int(y_pred[idx]),
            "review_snippet": str(meta["review"])[:240],
            "top_feature_attributions": top_feats,
            "top_clinical_tokens": tokens,
        }

    step = max(1, n // n_cases)
    qualitative_cases = [_summarize_case(i) for i in list(range(0, n, step))[:n_cases]]

    # Categorize 5 distinct, concrete clinical failure modes on misclassified examples
    err_mask = y_true != y_pred
    err_indices = np.where(err_mask)[0]
    conf_gap = np.abs(y_prob - y_true)

    rev_series = meta_df.iloc[:n]["review"].astype(str).reset_index(drop=True)
    cond_series = meta_df.iloc[:n]["condition"].astype(str).reset_index(drop=True)
    word_counts = rev_series.str.split().str.len().fillna(0).to_numpy()
    has_contrast = rev_series.str.contains(r"\b(?:but|however|although|side effect|nausea|pain|stopped)\b", case=False, regex=True).to_numpy()
    has_negation = rev_series.str.contains(r"\b(?:no|not|never|without|nothing)\b", case=False, regex=True).to_numpy()
    if condition_support is not None:
        cond_freq = np.asarray(condition_support, dtype=np.float64)[:n]
    else:
        cond_freq = cond_series.map(cond_series.value_counts()).to_numpy()

    used: set[int] = set()
    last_pick_matched = {"value": True}

    def _pick_error(cond_bool: np.ndarray, prefer_fp: bool | None = None) -> int | None:
        cands = [i for i in err_indices if cond_bool[i] and i not in used]
        last_pick_matched["value"] = bool(cands)
        if prefer_fp is True:
            fp_cands = [i for i in cands if y_true[i] == 0 and y_pred[i] == 1]
            if fp_cands:
                cands = fp_cands
        elif prefer_fp is False:
            fn_cands = [i for i in cands if y_true[i] == 1 and y_pred[i] == 0]
            if fn_cands:
                cands = fn_cands
        if not cands:
            cands = [i for i in err_indices if i not in used]
        if not cands:
            return None
        best_i = max(cands, key=lambda idx: float(conf_gap[idx]))
        used.add(int(best_i))
        return int(best_i)

    mode_specs = [
        (
            "Efficacy-Toxicity Dissociation (False Positive)",
            has_contrast,
            True,
            "High clinical risk: drug relieved primary symptoms in prose yet caused intolerable adverse effects (low patient rating); automated reliance could perpetuate an unsafe regimen.",
            "Clinician reviews token saliency alongside adverse-symptom phrases and verifies tolerability directly with the patient.",
        ),
        (
            "Contrastive Negation / Baseline History (False Negative)",
            has_negation,
            False,
            "Moderate clinical risk: narrative describes severe pre-treatment symptoms or prior failed drugs before stating improvement, misleading bag-of-ngrams polarity.",
            "Clinician inspects highlighted temporal/negated phrases in the review and confirms longitudinal symptom trajectory in the EHR.",
        ),
        (
            "Low-Context / Terse Patient Report",
            word_counts <= 18,
            None,
            "Moderate risk: brief reviews (<18 words) force over-reliance on population drug/condition priors rather than patient-specific evidence.",
            "Flag low-token predictions with elevated uncertainty and defer entirely to clinical consultation.",
        ),
        (
            "Rare / Off-Label Condition Prior Shift",
            cond_freq < 30,
            None,
            "High subgroup equity risk: sparse condition support shifts shrunk priors toward global drug averages that may not hold for off-label indications.",
            "Display condition training support count in the decision interface and require specialist review when support < 50.",
        ),
        (
            "Borderline Satisfaction / Partial Response Ambiguity",
            (meta_df.iloc[:n]["rating"].to_numpy() >= 5.0) & (meta_df.iloc[:n]["rating"].to_numpy() <= 8.0),
            None,
            "Low-to-moderate risk: partial clinical responders near the binarization boundary exhibit inherently noisy decision margins.",
            "Use calibrated probabilities and operating-point intervals rather than hard binary labels near intermediate scores.",
        ),
    ]

    structured_failures = []
    for mode_name, mask_arr, pref_fp, harm_note, safeguard in mode_specs:
        chosen = _pick_error(mask_arr, prefer_fp=pref_fp)
        if chosen is not None:
            case_dict = _summarize_case(chosen)
            case_dict["failure_category"] = mode_name
            case_dict["matches_category_criterion"] = last_pick_matched["value"]
            case_dict["patient_harm_assessment"] = harm_note
            case_dict["clinician_detection_mechanism"] = safeguard
            structured_failures.append(case_dict)

    mean_abs = np.abs(attributions).mean(axis=0)
    top_global_idx = np.argsort(mean_abs)[::-1][:16]
    global_importance = [
        {"feature": feature_names[j], "mean_abs_attribution": round(float(mean_abs[j]), 5)}
        for j in top_global_idx
    ]

    return {
        "global_feature_importance": global_importance,
        "qualitative_cases": qualitative_cases,
        "structured_failure_modes": structured_failures,
    }
