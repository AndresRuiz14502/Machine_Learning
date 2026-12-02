"""Workshop 6 — End-to-End Medical Domain Adaptation, Evaluation, and IEEE Figure Pipeline.

Executes full-scale retraining and domain transfer on the UCI ML Drug Review Dataset
(161,297 train/val reviews + 53,766 held-out test reviews = 215,063 total records) across:
  1. Primary task `positive_outcome` (rating >= 7.0: therapeutic efficacy & adherence)
  2. Pharmacovigilance task `adverse_risk` (rating <= 3.0: ~22% minority adverse/failure triage)
  3. Systematic ablations (MovieLens frozen vs. fine-tuned vs. domain-pretrained vs. scratch;
     with vs. without clinical preprocessing; unweighted vs. cost-sensitive vs. jitter vs.
     Workshop 5 WGAN-GP and cGAN synthetic minority balancing)
  4. Clinical operating points, calibration, Decision Curve Analysis, subgroup fairness audit,
     Integrated Gradients + token-level review saliency, and Master W1-W6 Comparison Table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from src.interpretability import (
    compute_integrated_gradients,
    extract_interpretability_cases,
    verify_ig_completeness,
)
from src.medical_metrics import (
    bootstrap_clinical_ci,
    calibration_curve_bins,
    compute_clinical_metrics,
    select_clinical_operating_points,
    subgroup_fairness_audit,
    threshold_sweep,
)
from src.medical_preprocessing import (
    FEATURE_DIM,
    SEED,
    balance_and_augment_medical_data,
    prepare_medical_datasets,
)
from src.transfer import (
    ClinicalMLP,
    HybridDrugNet,
    TransferredAEClassifier,
    TransferredVAEClassifier,
    augment_minority_with_generator,
    predict_proba,
    pretrain_medical_autoencoder,
    set_transfer_seeds,
    train_medical_cgan,
    train_medical_classifier,
    train_medical_minority_wgan_gp,
    train_w1_medical_baselines,
)

W6_RUNS_DIR = PROJECT_ROOT / "runs" / "workshop6"
CKPT_DIR = PROJECT_ROOT / "checkpoints"

# Official MovieLens W1-W5 & Published UCI Drug Review Benchmarks for Master Comparison Table
HISTORICAL_AND_PUBLISHED_BENCHMARKS: list[dict[str, Any]] = [
    {
        "stage": "W1 (MovieLens 32M)",
        "model": "Logistic Regression (64-D)",
        "domain": "Movie Recommendation",
        "accuracy": 0.7134,
        "sensitivity": 0.6270,
        "specificity": None,
        "ppv": 0.6026,
        "npv": None,
        "f1": 0.6146,
        "roc_auc": 0.7604,
        "notes": "Original domain linear baseline (test split)",
    },
    {
        "stage": "W1 (MovieLens 32M)",
        "model": "Random Forest Classifier",
        "domain": "Movie Recommendation",
        "accuracy": 0.7031,
        "sensitivity": 0.6914,
        "specificity": None,
        "ppv": 0.5773,
        "npv": None,
        "f1": 0.6293,
        "roc_auc": 0.7645,
        "notes": "Original domain tree ensemble",
    },
    {
        "stage": "W2 (MovieLens 32M)",
        "model": "HybridNeuMF (GMF + Deep MLP)",
        "domain": "Movie Recommendation",
        "accuracy": 0.7156,
        "sensitivity": 0.7651,
        "specificity": None,
        "ppv": 0.5838,
        "npv": None,
        "f1": 0.6623,
        "roc_auc": 0.7942,
        "notes": "Source checkpoint checkpoints/model_best.pt",
    },
    {
        "stage": "W3 (MovieLens 32M)",
        "model": "Slot-Shared Dueling Double DQN",
        "domain": "Sequential Rec. MDP",
        "accuracy": None,
        "sensitivity": None,
        "specificity": None,
        "ppv": 0.6480,
        "npv": None,
        "f1": None,
        "roc_auc": None,
        "notes": "Return=6.4798, NDCG@10=0.6767 (negative transfer to cross-sectional logs)",
    },
    {
        "stage": "W4 (MovieLens 32M)",
        "model": "Variational Autoencoder (beta=4.0)",
        "domain": "Unsupervised Anomaly",
        "accuracy": 0.6528,
        "sensitivity": 0.9270,
        "specificity": None,
        "ppv": 0.6620,
        "npv": None,
        "f1": 0.7724,
        "roc_auc": 0.6964,
        "notes": "Source encoders checkpoints/ae_best.pt & vae_best.pt",
    },
    {
        "stage": "W5 (MovieLens 32M)",
        "model": "64-D MLP + WGAN-GP / cGAN",
        "domain": "Generative Augmentation",
        "accuracy": None,
        "sensitivity": None,
        "specificity": None,
        "ppv": None,
        "npv": None,
        "f1": 0.6678,
        "roc_auc": None,
        "notes": "Tabular Frechet=0.1107 (WGAN-GP vs 0.7327 Vanilla GAN)",
    },
    {
        "stage": "Published Benchmark",
        "model": "Grasser et al. (2018) Logistic Reg.",
        "domain": "UCI Drug Review (3-class/binary)",
        "accuracy": None,
        "sensitivity": None,
        "specificity": None,
        "ppv": None,
        "npv": None,
        "f1": None,
        "roc_auc": None,
        "notes": "Dataset creators; three-class task on the random official split (not directly comparable)",
    },
]


# ---------------------------------------------------------------------------
# Publication-Quality IEEE Figures (300 DPI)
# ---------------------------------------------------------------------------
def draw_transfer_architecture_diagram(out_path: Path) -> None:
    """Render Figure 1: W1-W5 -> W6 Medical Domain Transfer & Clinical Integration schematic."""
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig, ax = plt.subplots(figsize=(13.5, 3.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.5,rounding_size=1.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontweight="bold", fontsize=9.2, color="#0f172a")
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=8.0, color="#1e293b")

    def _arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=1.4, color="#334155"),
        )

    _box(
        1.0,
        4.0,
        20.5,
        24.5,
        "1. Source Domain (W1-W5)\nMovieLens 32M Checkpoints",
        "W1: Bias & Linear Priors\nW2: HybridNeuMF Tower (181->32)\nW3: D3QN MDP (Neg. Transfer)\nW4: AE / beta-VAE (64->16)\nW5: cGAN & WGAN-GP (64-D)",
        "#eff6ff",
        "#2563eb",
    )
    _box(
        25.0,
        4.0,
        22.5,
        24.5,
        "2. Leak-Free Clinical Data\nUCI Drug Review (N=215,063)",
        "Chronological Train/Val + Test\nHTML & Condition Sanitization\nNegation TF-IDF SVD (48-D)\nShrunk Drug/Cond Priors (8-D)\nCohort Indicators (8-D) -> 64-D",
        "#ecfdf5",
        "#059669",
    )
    _box(
        51.0,
        4.0,
        23.5,
        24.5,
        "3. Medical Domain Transfer\n& Imbalance Adaptation",
        "A) Frozen W4 AE/VAE Encoders\nB) 2-Phase Fine-Tuned AE/VAE\nC) HybridDrugNet (W2 Backbone)\nD) W5 cGAN / WGAN-GP Minority\n   Synthesis (Adverse Risk <=3)",
        "#fefce8",
        "#ca8a04",
    )
    _box(
        78.0,
        4.0,
        21.0,
        24.5,
        "4. Clinical Validation &\nSaMD Safeguards",
        "Sens / Spec / PPV / NPV / ECE\nValidation Operating Thresholds\nDecision Curve Net Benefit\nSVD->Token Integrated Gradients\nSubgroup & Rare-Disease Audit",
        "#fdf2f8",
        "#db2777",
    )

    _arrow(21.7, 16.2, 24.8, 16.2)
    _arrow(47.7, 16.2, 50.8, 16.2)
    _arrow(74.7, 16.2, 77.8, 16.2)

    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_clinical_evaluation_curves(
    y_test: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    best_name: str,
    sweep_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render Figure 2: (a) ROC Curves, (b) Calibration & Threshold Trade-off, (c) Decision Curve."""
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.3), dpi=300)

    palette = [
        ("W5_ClinicalMLP_Unweighted", "ClinicalMLP (Unweighted)", "#059669", "-", 2.2),
        ("W2_HybridDrugNet_Transferred", "W2 HybridDrugNet (Transferred)", "#1d4ed8", "--", 1.9),
        ("W4_RandomInit_AE_FineTuned", "W4 AE Random Init (Control)", "#7c3aed", "-.", 1.8),
        ("W4_MovieLens_AE_FineTuned", "W4 MovieLens-AE (Fine-Tuned)", "#d97706", ":", 1.8),
        ("W4_MovieLens_AE_Frozen", "W4 MovieLens-AE (Frozen Reuse)", "#dc2626", "--", 1.6),
        ("W1_LogisticRegression", "W1 Logistic Regression", "#475569", ":", 1.5),
    ]

    ax0 = axes[0]
    for key, label, color, ls, lw in palette:
        if key not in probs_dict:
            continue
        fpr, tpr, _ = roc_curve(y_test, probs_dict[key])
        auc_v = compute_clinical_metrics(y_test, probs_dict[key])["roc_auc"]
        ax0.plot(fpr, tpr, label=f"{label} ({auc_v:.4f})", color=color, linestyle=ls, linewidth=lw)
    ax0.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.0)
    ax0.set_title("(a) Held-Out Test ROC Comparison (N=53,766)")
    ax0.set_xlabel("1 - Specificity (False Positive Rate)")
    ax0.set_ylabel("Sensitivity (True Positive Rate)")
    ax0.grid(alpha=0.28)
    ax0.legend(loc="lower right", fontsize=7.6, frameon=True)

    ax1 = axes[1]
    ax1.plot(sweep_df["threshold"], sweep_df["sensitivity"], marker="o", markersize=4, lw=2.0, color="#1d4ed8", label="Sensitivity")
    ax1.plot(sweep_df["threshold"], sweep_df["specificity"], marker="s", markersize=4, lw=2.0, color="#dc2626", label="Specificity")
    ax1.plot(sweep_df["threshold"], sweep_df["ppv"], marker="^", markersize=4, lw=1.7, color="#059669", label="PPV")
    ax1.plot(sweep_df["threshold"], sweep_df["npv"], marker="d", markersize=4, lw=1.7, color="#7c3aed", label="NPV")
    cal_df = calibration_curve_bins(y_test, probs_dict[best_name], n_bins=10)
    ax1.plot(cal_df["mean_pred"], cal_df["empirical_pos"], linestyle=":", lw=1.8, color="#0f172a", label="Calibration (Emp. vs Pred.)")
    ax1.set_title("(b) Operating Thresholds & Calibration")
    ax1.set_xlabel("Decision Probability Threshold / Mean Predicted")
    ax1.set_ylabel("Clinical Metric / Empirical Rate")
    ax1.set_xlim(0.08, 0.92)
    ax1.set_ylim(0.25, 1.01)
    ax1.grid(alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    ax2 = axes[2]
    ax2.plot(sweep_df["threshold"], sweep_df["net_benefit"], lw=2.3, color="#1d4ed8", label="Champion Model")
    ax2.plot(sweep_df["threshold"], sweep_df["treat_all_net_benefit"], lw=1.6, linestyle="--", color="#dc2626", label="Treat-All Strategy")
    ax2.axhline(0.0, lw=1.4, linestyle=":", color="#334155", label="Treat-None Strategy")
    ax2.set_title("(c) Clinical Decision Curve Analysis")
    ax2.set_xlabel("Threshold Probability $p_t$")
    ax2.set_ylabel("Net Benefit")
    ax2.set_xlim(0.10, 0.85)
    ax2.set_ylim(-0.08, max(0.68, float(sweep_df["net_benefit"].max()) + 0.04))
    ax2.grid(alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_interpretability_fairness_ablation(
    interp_summary: dict[str, Any],
    fairness_df: pd.DataFrame,
    adv_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Render Figure 3: (a) Global IG Attributions, (b) Subgroup Fairness, (c) Adverse-Risk GAN Ablation."""
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.3})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5), dpi=300)

    # Panel (a): Top 12 global Integrated Gradients features
    ax0 = axes[0]
    top_feats = interp_summary["global_feature_importance"][:12][::-1]
    f_names = [r["feature"].replace("condition_", "cond_").replace("_shrunk", "") for r in top_feats]
    f_vals = [r["mean_abs_attribution"] for r in top_feats]
    ax0.barh(f_names, f_vals, color="#2563eb", alpha=0.88)
    ax0.set_title("(a) Global Integrated Gradients (Top 12)")
    ax0.set_xlabel("Mean |IG Attribution| (Logit Units)")
    ax0.grid(axis="x", alpha=0.28)

    # Panel (b): Subgroup fairness across major & rare conditions
    ax1 = axes[1]
    sub_df = fairness_df[fairness_df["cohort_type"].isin(["Major Condition", "Rare Disease Cohort"])].copy()
    sub_df = sub_df.iloc[::-1]
    short_labels = [
        s.replace("Conditions (<50 reviews)", "(<50)").replace("Birth Control", "Birth Ctrl")[:18]
        for s in sub_df["subgroup"]
    ]
    y_pos = np.arange(len(sub_df))
    h = 0.27
    ax1.barh(y_pos + h, sub_df["sensitivity"], height=h, color="#1d4ed8", label="Sensitivity")
    ax1.barh(y_pos, sub_df["specificity"], height=h, color="#059669", label="Specificity")
    ax1.barh(y_pos - h, sub_df["roc_auc"], height=h, color="#d97706", label="ROC-AUC")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, fontsize=8.0)
    ax1.set_xlim(0.35, 1.03)
    ax1.set_title("(b) Subgroup & Rare-Disease Audit")
    ax1.set_xlabel("Held-Out Test Score")
    ax1.grid(axis="x", alpha=0.28)
    ax1.legend(loc="lower right", fontsize=7.4, framealpha=0.92)

    # Panel (c): Adverse-risk (~22% minority) class-balancing & W5 GAN ablation
    ax2 = axes[2]
    adv_order = [
        ("AdvRisk_MLP_Unweighted", "Unweighted\nMLP"),
        ("AdvRisk_MLP_CostSensitive", "Cost-Sens.\npos_weight"),
        ("AdvRisk_MLP_OversampleJitter", "Clinical\nJitter"),
        ("AdvRisk_MLP_W5_WGAN_GP", "W5 Minority\nWGAN-GP"),
        ("AdvRisk_MLP_W5_cGAN", "W5 Cond.\ncGAN"),
        ("AdvRisk_W2_HybridDrugNet", "W2 Hybrid\nTransferred"),
    ]
    present = [(k, lbl) for k, lbl in adv_order if k in adv_results]
    x_idx = np.arange(len(present))
    w = 0.26
    sens_v = [adv_results[k]["sensitivity"] for k, _ in present]
    spec_v = [adv_results[k]["specificity"] for k, _ in present]
    auc_v = [adv_results[k]["roc_auc"] for k, _ in present]
    ax2.bar(x_idx - w, sens_v, width=w, color="#dc2626", label="Sensitivity")
    ax2.bar(x_idx, spec_v, width=w, color="#059669", label="Specificity")
    ax2.bar(x_idx + w, auc_v, width=w, color="#1d4ed8", label="ROC-AUC")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([lbl for _, lbl in present], fontsize=7.8)
    ax2.set_ylim(0.35, 1.0)
    ax2.set_title("(c) Adverse-Risk (<=3) Balancing & W5 GAN")
    ax2.set_ylabel("Held-Out Test Score")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full Pipeline Runner & Checkpoint-Only Reproducible Evaluator
# ---------------------------------------------------------------------------
def build_master_comparison_table(
    pos_results: dict[str, dict[str, Any]],
    adv_results: dict[str, dict[str, Any]],
    operating_points: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Assemble the cumulative W1-W6 + published benchmarks + threshold operating table."""
    rows: list[dict[str, Any]] = list(HISTORICAL_AND_PUBLISHED_BENCHMARKS)

    label_map = {
        "W1_DrugCondBias": ("W6 Baseline (W1->Med)", "Drug+Condition Shrunk Bias"),
        "W1_LogisticRegression": ("W6 Baseline (W1->Med)", "Logistic Regression (64-D Clinical)"),
        "W1_HistGradientBoosting": ("W6 Baseline (W1->Med)", "HistGradientBoosting (64-D Clinical)"),
        "W4_MovieLens_AE_Frozen": ("W6 Transfer (W4 Frozen)", "MovieLens AE Frozen Encoder"),
        "W4_MovieLens_VAE_Frozen": ("W6 Transfer (W4 Frozen)", "MovieLens beta-VAE Frozen Encoder"),
        "W4_MovieLens_AE_FineTuned": ("W6 Transfer (W4 Fine-Tune)", "MovieLens AE 2-Phase Fine-Tuned"),
        "W4_RandomInit_AE_FineTuned": ("W6 Control (Random-Init AE)", "Same AE, Random Init, Same Schedule"),
        "W4_MedPretrained_AE_FineTuned": ("W6 Transfer (Domain AE)", "Medical-Pretrained AE Fine-Tuned"),
        "W5_ClinicalMLP_Unweighted": ("W6 Scratch MLP", "ClinicalMLP Unweighted"),
        "W5_ClinicalMLP_CostSensitive": ("W6 Scratch MLP", "ClinicalMLP Cost-Sensitive"),
        "W5_ClinicalMLP_cGAN": ("W6 MLP + W5 cGAN", "ClinicalMLP + W5 cGAN Balancing"),
        "W2_HybridDrugNet_Scratch": ("W6 Control (W2 Scratch)", "HybridDrugNet (Random Init, Same Schedule)"),
        "W2_HybridDrugNet_Transferred": ("W6 Transfer (W2 Backbone)", "HybridDrugNet (W2 NeuMF Backbone)"),
        "Ablation_NoUsefulCount_MLP": ("W6 Ablation", "ClinicalMLP without usefulCount"),
        "Ablation_NoPriors_MLP": ("W6 Ablation", "ClinicalMLP without Drug/Condition Priors"),
        "Ablation_RawText_MLP": ("W6 Ablation", "ClinicalMLP Raw Text + Priors"),
        "Ablation_NoClinicalPrep_MLP": ("W6 Ablation", "ClinicalMLP Raw Text, No Priors"),
    }

    for key, (stage, model_lbl) in label_map.items():
        if key not in pos_results:
            continue
        m = pos_results[key]
        rows.append(
            {
                "stage": stage,
                "model": model_lbl,
                "domain": "UCI Drug Review (Positive >=7)",
                "accuracy": m["accuracy"],
                "sensitivity": m["sensitivity"],
                "specificity": m["specificity"],
                "ppv": m["ppv"],
                "npv": m["npv"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "notes": f"t=0.50, ECE={m['ece']:.4f}, kappa={m['cohen_kappa']:.4f}",
            }
        )

    for op_key, op_lbl in (
        ("high_sensitivity_screening", "Champion @ High-Sensitivity Screening"),
        ("youden_balanced", "Champion @ Youden Optimal Balance"),
        ("high_specificity_confirmation", "Champion @ High-Specificity Confirmation"),
    ):
        if op_key in operating_points:
            m = operating_points[op_key]
            rows.append(
                {
                    "stage": "W6 Operating Point",
                    "model": op_lbl,
                    "domain": "UCI Drug Review (Positive >=7)",
                    "accuracy": m["accuracy"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "ppv": m["ppv"],
                    "npv": m["npv"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "notes": f"Val-tuned threshold t={m['threshold']:.4f}, NetBenefit={m['net_benefit']:.4f}",
                }
            )

    for adv_key, adv_lbl in (
        ("AdvRisk_MLP_Unweighted", "Adverse-Risk MLP (Unweighted)"),
        ("AdvRisk_MLP_W5_WGAN_GP", "Adverse-Risk MLP + W5 WGAN-GP"),
        ("AdvRisk_MLP_W5_cGAN", "Adverse-Risk MLP + W5 cGAN"),
        ("AdvRisk_W2_HybridDrugNet", "Adverse-Risk HybridDrugNet (Transferred)"),
    ):
        if adv_key in adv_results:
            m = adv_results[adv_key]
            rows.append(
                {
                    "stage": "W6 Pharmacovigilance",
                    "model": adv_lbl,
                    "domain": "UCI Drug Review (Adverse <=3)",
                    "accuracy": m["accuracy"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "ppv": m["ppv"],
                    "npv": m["npv"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "notes": f"Minority ~22%, PR-AUC={m['pr_auc']:.4f}, ECE={m['ece']:.4f}",
                }
            )

    return pd.DataFrame(rows)


EXTRA_SEEDS: tuple[int, ...] = (7, 123)


def _zero_columns(X: np.ndarray, cols: list[int]) -> np.ndarray:
    """Remove features by fixing their standardized columns at the training mean (0)."""
    X_out = X.copy()
    X_out[:, cols] = 0.0
    return X_out


def _real_vs_synthetic_auc(X_real: np.ndarray, X_syn: np.ndarray, seed: int = SEED, n_max: int = 20_000) -> float:
    """Classifier two-sample test: held-out ROC-AUC for separating real from synthetic vectors (0.5 = indistinguishable)."""
    if len(X_real) == 0 or len(X_syn) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    a = X_real[rng.choice(len(X_real), min(n_max, len(X_real)), replace=False)]
    b = X_syn[rng.choice(len(X_syn), min(n_max, len(X_syn)), replace=False)]
    X = np.vstack([a, b])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    X_fit, X_hold, y_fit, y_hold = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(X_fit, y_fit)
    return round(float(roc_auc_score(y_hold, clf.predict_proba(X_hold)[:, 1])), 4)


def _verify_from_artifacts(device: torch.device) -> dict[str, Any]:
    """Recompute all reported test metrics from saved probabilities, re-score the champion
    checkpoint on re-fitted features, and regenerate Figures 1-3 without retraining."""
    summary = json.loads((W6_RUNS_DIR / "medical_metrics_summary.json").read_text(encoding="utf-8"))
    npz = np.load(W6_RUNS_DIR / "test_probabilities.npz")
    y_pos, y_adv = npz["y_pos_test"].astype(np.int64), npz["y_adv_test"].astype(np.int64)
    worst = 0.0
    for group, prefix, y in (("positive_outcome_models", "pos__", y_pos), ("adverse_risk_models", "adv__", y_adv)):
        for name, ref in summary[group].items():
            if prefix + name not in npz:
                continue
            m = compute_clinical_metrics(y, npz[prefix + name])
            worst = max(worst, *(abs(float(m[k]) - float(ref[k])) for k in ("roc_auc", "sensitivity", "specificity", "ece")))
    print(f"[W6 eval-only] Max |recomputed - reported| over all test metrics: {worst:.6f}")

    data = prepare_medical_datasets(seed=SEED)
    payload = torch.load(CKPT_DIR / "medical_mlp_best.pt", map_location=device, weights_only=False)
    mlp = ClinicalMLP(in_dim=FEATURE_DIM).to(device)
    mlp.load_state_dict(payload["model_state_dict"])
    name = payload.get("model_name", summary["best_model"])
    auc = compute_clinical_metrics(data["y_pos_test"], predict_proba(mlp, data["X_test"], device))["roc_auc"]
    print(
        f"[W6 eval-only] {name} checkpoint on re-fitted features: ROC-AUC={auc:.4f} "
        f"(reported {summary['positive_outcome_models'][name]['roc_auc']:.4f})"
    )

    pos_probs = {k[len("pos__"):]: npz[k] for k in npz.files if k.startswith("pos__")}
    sweep_df = pd.read_csv(W6_RUNS_DIR / "threshold_analysis.csv")
    fairness_df = pd.read_csv(W6_RUNS_DIR / "subgroup_fairness.csv")
    interp_summary = json.loads((W6_RUNS_DIR / "interpretability_cases.json").read_text(encoding="utf-8"))
    draw_transfer_architecture_diagram(W6_RUNS_DIR / "fig1_transfer_architecture.png")
    draw_clinical_evaluation_curves(y_pos, pos_probs, summary["best_model"], sweep_df, W6_RUNS_DIR / "fig2_clinical_evaluation_curves.png")
    draw_interpretability_fairness_ablation(
        interp_summary, fairness_df, summary["adverse_risk_models"], W6_RUNS_DIR / "fig3_interpretability_fairness_ablation.png"
    )
    print("[W6 eval-only] Figures 1-3 regenerated from saved artifacts.")
    return summary


def run_medical_pipeline(
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    epochs: int = 18,
    gan_epochs: int = 22,
    eval_only: bool = False,
    n_extra_seeds: int = 2,
) -> dict[str, Any]:
    """Run full Workshop 6 training & evaluation (or artifact-based verification with eval_only)."""
    t0 = time.time()
    W6_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[W6] Device: {device} ({gpu_name}) | max_train_rows={max_train_rows} | eval_only={eval_only}")
    if eval_only:
        return _verify_from_artifacts(device)

    # 1. Leak-free clinical dataset preparation (out-of-fold priors, duplicate-review audit)
    data = prepare_medical_datasets(max_train_rows=max_train_rows, max_test_rows=max_test_rows, seed=SEED)
    X_tr, X_va, X_te = data["X_train"], data["X_val"], data["X_test"]
    y_pos_tr, y_pos_va, y_pos_te = data["y_pos_train"], data["y_pos_val"], data["y_pos_test"]
    y_adv_tr, y_adv_va, y_adv_te = data["y_adv_train"], data["y_adv_val"], data["y_adv_test"]
    d_tr, c_tr = data["drug_idx_train"], data["cond_idx_train"]
    d_va, c_va = data["drug_idx_val"], data["cond_idx_val"]
    d_te, c_te = data["drug_idx_test"], data["cond_idx_test"]
    gan_lo, gan_span = data["gan_lo"], data["gan_span"]
    dup_te = data["test_duplicate_mask"]
    clean_te = ~dup_te
    fnames = data["feature_names"]
    idx_priors = [fnames.index(n) for n in ("drug_prior_shrunk", "condition_prior_shrunk", "drug_support_log", "condition_support_log")]
    idx_useful = [fnames.index("useful_count_log")]
    print(
        f"[W6] Split sizes -> train={len(X_tr):,}, val={len(X_va):,}, test={len(X_te):,} | "
        f"test reviews duplicated in train/val: {int(dup_te.sum()):,} ({dup_te.mean():.1%})"
    )

    warmup = max(3, epochs // 4)
    hyb_kw = dict(drug_train=d_tr, cond_train=c_tr, drug_val=d_va, cond_val=c_va, is_hybrid=True)
    unw = dict(use_class_weights=False)
    cs = dict(use_class_weights=True)
    two_phase = dict(use_class_weights=True, warmup_frozen_epochs=warmup, lr=1e-3, fine_tune_lr=4e-4)
    hyb_sched = dict(use_class_weights=True, warmup_frozen_epochs=warmup, lr=1.2e-3, fine_tune_lr=5e-4)

    def _fit(build_fn, X_fit, y_fit, X_val_, y_val_, seed: int = SEED, hybrid: bool = False, **kw):
        set_transfer_seeds(seed)
        return train_medical_classifier(
            build_fn(), X_fit, y_fit, X_val_, y_val_, device, epochs=epochs, seed=seed, **(hyb_kw if hybrid else {}), **kw
        )

    def _proba(model, X, split: str, hybrid: bool = False) -> np.ndarray:
        if not hybrid:
            return predict_proba(model, X, device)
        d, c = (d_va, c_va) if split == "val" else (d_te, c_te)
        return predict_proba(model, X, device, d, c, is_hybrid=True)

    pos_results: dict[str, dict[str, Any]] = {}
    pos_val_probs: dict[str, np.ndarray] = {}
    pos_test_probs: dict[str, np.ndarray] = {}
    histories: dict[str, Any] = {}
    torch_models: dict[str, tuple[Any, bool]] = {}
    seed_specs: dict[str, tuple[Any, dict[str, Any], bool, np.ndarray, np.ndarray, np.ndarray]] = {}
    n_matched: dict[str, int] = {}

    def _register(name: str, model, hybrid: bool = False, hist=None) -> None:
        pos_val_probs[name] = _proba(model, X_va, "val", hybrid)
        pos_test_probs[name] = _proba(model, X_te, "test", hybrid)
        pos_results[name] = compute_clinical_metrics(y_pos_te, pos_test_probs[name])
        torch_models[name] = (model, hybrid)
        if hist is not None:
            histories[name] = hist

    # 2. W1 classical baselines retrained on clinical data
    w1_preds = train_w1_medical_baselines(
        X_tr, y_pos_tr, X_va, X_te, d_tr, c_tr, d_va, c_va, d_te, c_te, data["n_drugs"], data["n_conditions"]
    )
    for k, pair in w1_preds.items():
        pos_val_probs[k], pos_test_probs[k] = pair["val"], pair["test"]
        pos_results[k] = compute_clinical_metrics(y_pos_te, pair["test"])

    ml_ae_ckpt, ml_vae_ckpt, ml_w2_ckpt = CKPT_DIR / "ae_best.pt", CKPT_DIR / "vae_best.pt", CKPT_DIR / "model_best.pt"

    # 3. Strategy A: frozen MovieLens W4 AE / beta-VAE feature reuse
    def _ae_ml_frozen():
        m = TransferredAEClassifier(input_dim=FEATURE_DIM, z_dim=16, freeze_encoder=True)
        n_matched["ae"] = m.load_pretrained_encoder(ml_ae_ckpt, device)
        return m

    def _vae_ml_frozen():
        m = TransferredVAEClassifier(input_dim=FEATURE_DIM, z_dim=16, beta=4.0, freeze_encoder=True)
        n_matched["vae"] = m.load_pretrained_encoder(ml_vae_ckpt, device)
        return m

    m, h = _fit(_ae_ml_frozen, X_tr, y_pos_tr, X_va, y_pos_va, **cs)
    _register("W4_MovieLens_AE_Frozen", m, hist=h)
    m, _ = _fit(_vae_ml_frozen, X_tr, y_pos_tr, X_va, y_pos_va, **cs)
    _register("W4_MovieLens_VAE_Frozen", m)

    # 4. Strategy B: identical two-phase schedule for MovieLens AE, random-init AE (control), medical AE
    def _ae_ml_ft():
        m = TransferredAEClassifier(input_dim=FEATURE_DIM, z_dim=16, freeze_encoder=False)
        m.load_pretrained_encoder(ml_ae_ckpt, device)
        return m

    def _ae_rand_ft():
        return TransferredAEClassifier(input_dim=FEATURE_DIM, z_dim=16, freeze_encoder=False)

    for name, build in (("W4_MovieLens_AE_FineTuned", _ae_ml_ft), ("W4_RandomInit_AE_FineTuned", _ae_rand_ft)):
        m, h = _fit(build, X_tr, y_pos_tr, X_va, y_pos_va, **two_phase)
        _register(name, m, hist=h)
        seed_specs[name] = (build, two_phase, False, X_tr, X_va, X_te)

    set_transfer_seeds(SEED)
    med_ae, med_ae_losses = pretrain_medical_autoencoder(X_tr, device=device, z_dim=16, epochs=max(8, epochs // 2))

    def _ae_med_ft():
        m = TransferredAEClassifier(input_dim=FEATURE_DIM, z_dim=16, freeze_encoder=False)
        m.autoencoder.load_state_dict(med_ae.state_dict())
        return m

    m, h = _fit(_ae_med_ft, X_tr, y_pos_tr, X_va, y_pos_va, **two_phase)
    torch.save({"model_state_dict": m.state_dict(), "pretrain_mse": med_ae_losses}, CKPT_DIR / "medical_ae_transferred.pt")
    _register("W4_MedPretrained_AE_FineTuned", m, hist=h)

    # 5. ClinicalMLP (new W6 tabular classifier): unweighted, cost-sensitive, W5 cGAN balancing
    def mlp_build():
        return ClinicalMLP(in_dim=FEATURE_DIM)

    m, h = _fit(mlp_build, X_tr, y_pos_tr, X_va, y_pos_va, **unw)
    _register("W5_ClinicalMLP_Unweighted", m, hist=h)
    seed_specs["W5_ClinicalMLP_Unweighted"] = (mlp_build, unw, False, X_tr, X_va, X_te)
    m, h = _fit(mlp_build, X_tr, y_pos_tr, X_va, y_pos_va, **cs)
    _register("W5_ClinicalMLP_CostSensitive", m, hist=h)

    set_transfer_seeds(SEED)
    cgan_pos, cgan_pos_hist = train_medical_cgan(X_tr, y_pos_tr, gan_lo, gan_span, device=device, epochs=gan_epochs)
    X_tr_pos_cgan, y_tr_pos_cgan, X_syn_pos = augment_minority_with_generator(
        X_tr, y_pos_tr, cgan_pos, gan_lo, gan_span, device=device, conditional=True, return_synthetic=True
    )
    m, _ = _fit(mlp_build, X_tr_pos_cgan, y_tr_pos_cgan, X_va, y_pos_va, **unw)
    _register("W5_ClinicalMLP_cGAN", m)

    # 6. Strategy C: W2 HybridNeuMF -> HybridDrugNet, scratch vs. transferred under the SAME schedule
    def _hyb_scratch():
        return HybridDrugNet(n_drugs=data["n_drugs"], n_conditions=data["n_conditions"])

    def _hyb_transfer():
        m = HybridDrugNet(n_drugs=data["n_drugs"], n_conditions=data["n_conditions"])
        n_matched["w2"] = m.load_w2_neumf_backbone(ml_w2_ckpt, device)
        return m

    for name, build in (("W2_HybridDrugNet_Scratch", _hyb_scratch), ("W2_HybridDrugNet_Transferred", _hyb_transfer)):
        m, h = _fit(build, X_tr, y_pos_tr, X_va, y_pos_va, hybrid=True, **hyb_sched)
        _register(name, m, hybrid=True, hist=h)
        seed_specs[name] = (build, hyb_sched, True, X_tr, X_va, X_te)
    torch.save(
        {
            "model_state_dict": torch_models["W2_HybridDrugNet_Transferred"][0].state_dict(),
            "n_drugs": data["n_drugs"],
            "n_conditions": data["n_conditions"],
            "transferred_w2_tensors": n_matched.get("w2", 0),
        },
        CKPT_DIR / "medical_hybrid_best.pt",
    )

    # 7. Feature & preprocessing ablations, all against the W5_ClinicalMLP_Unweighted reference
    abl_test_probs: dict[str, np.ndarray] = {}

    def _ablate(name: str, Xf: np.ndarray, Xv: np.ndarray, Xt: np.ndarray) -> None:
        mdl, _ = _fit(mlp_build, Xf, y_pos_tr, Xv, y_pos_va, **unw)
        abl_test_probs[name] = predict_proba(mdl, Xt, device)
        pos_results[name] = compute_clinical_metrics(y_pos_te, abl_test_probs[name])

    no_useful = [_zero_columns(X, idx_useful) for X in (X_tr, X_va, X_te)]
    _ablate("Ablation_NoUsefulCount_MLP", *no_useful)
    seed_specs["Ablation_NoUsefulCount_MLP"] = (mlp_build, unw, False, *no_useful)
    _ablate("Ablation_NoPriors_MLP", *[_zero_columns(X, idx_priors) for X in (X_tr, X_va, X_te)])

    raw_data = prepare_medical_datasets(
        max_train_rows=max_train_rows, max_test_rows=max_test_rows, use_clinical_preprocessing=False, seed=SEED
    )
    _ablate("Ablation_NoClinicalPrep_MLP", raw_data["X_train"], raw_data["X_val"], raw_data["X_test"])
    # Raw text + clinical priors isolates the text-cleaning contribution (rows align by construction)
    for split in ("train_df", "val_df", "test_df"):
        assert np.array_equal(raw_data[split]["uniqueID"].to_numpy(), data[split]["uniqueID"].to_numpy())

    def _with_priors(X_raw: np.ndarray, X_clin: np.ndarray) -> np.ndarray:
        X_mix = X_raw.copy()
        X_mix[:, idx_priors] = X_clin[:, idx_priors]
        return X_mix

    _ablate(
        "Ablation_RawText_MLP",
        _with_priors(raw_data["X_train"], X_tr),
        _with_priors(raw_data["X_val"], X_va),
        _with_priors(raw_data["X_test"], X_te),
    )

    # 8. Seed robustness (3 seeds) for every transfer-vs-control comparison and the deployable model
    seed_robustness: dict[str, Any] = {}
    seeds_used = [SEED, *EXTRA_SEEDS[:n_extra_seeds]]
    for name, (build, kw, hybrid, Xf, Xv, Xt) in seed_specs.items():
        p_main = pos_test_probs[name] if name in pos_test_probs else abl_test_probs[name]
        full_aucs = [roc_auc_score(y_pos_te, p_main)]
        clean_aucs = [roc_auc_score(y_pos_te[clean_te], p_main[clean_te])]
        for s in seeds_used[1:]:
            mdl, _ = _fit(build, Xf, y_pos_tr, Xv, y_pos_va, seed=s, hybrid=hybrid, **kw)
            p = _proba(mdl, Xt, "test", hybrid)
            full_aucs.append(roc_auc_score(y_pos_te, p))
            clean_aucs.append(roc_auc_score(y_pos_te[clean_te], p[clean_te]))
        seed_robustness[name] = {
            "seeds": seeds_used,
            "test_auc": [round(float(a), 4) for a in full_aucs],
            "test_auc_mean": round(float(np.mean(full_aucs)), 4),
            "test_auc_std": round(float(np.std(full_aucs, ddof=1)) if len(full_aucs) > 1 else 0.0, 4),
            "dedup_auc": [round(float(a), 4) for a in clean_aucs],
            "dedup_auc_mean": round(float(np.mean(clean_aucs)), 4),
            "dedup_auc_std": round(float(np.std(clean_aucs, ddof=1)) if len(clean_aucs) > 1 else 0.0, 4),
        }

    # 9. Pharmacovigilance endpoint `adverse_risk` (rating <= 3.0) & W5 GAN balancing suite
    print("[W6] Running Pharmacovigilance Adverse-Risk (rating <= 3.0) & W5 GAN Imbalance Suite ...")
    adv_results: dict[str, dict[str, Any]] = {}
    adv_val_probs: dict[str, np.ndarray] = {}
    adv_test_probs: dict[str, np.ndarray] = {}

    def _adv(name: str, Xf: np.ndarray, yf: np.ndarray, build=mlp_build, hybrid: bool = False, **kw):
        mdl, _ = _fit(build, Xf, yf, X_va, y_adv_va, hybrid=hybrid, **kw)
        adv_val_probs[name] = _proba(mdl, X_va, "val", hybrid)
        adv_test_probs[name] = _proba(mdl, X_te, "test", hybrid)
        adv_results[name] = compute_clinical_metrics(y_adv_te, adv_test_probs[name])
        return mdl

    _adv("AdvRisk_MLP_Unweighted", X_tr, y_adv_tr, **unw)
    m_adv_cs = _adv("AdvRisk_MLP_CostSensitive", X_tr, y_adv_tr, **cs)
    torch.save(
        {"model_state_dict": m_adv_cs.state_dict(), "model_name": "AdvRisk_MLP_CostSensitive"},
        CKPT_DIR / "medical_adverse_mlp_best.pt",
    )
    X_adv_jit, y_adv_jit = balance_and_augment_medical_data(X_tr, y_adv_tr, strategy="oversample_jitter", seed=SEED)
    _adv("AdvRisk_MLP_OversampleJitter", X_adv_jit, y_adv_jit, **unw)

    X_adv_min = X_tr[y_adv_tr == 1]
    set_transfer_seeds(SEED)
    wgan_adv, wgan_adv_hist = train_medical_minority_wgan_gp(X_adv_min, gan_lo, gan_span, device=device, epochs=gan_epochs)
    X_adv_wgan, y_adv_wgan, X_syn_wgan = augment_minority_with_generator(
        X_tr, y_adv_tr, wgan_adv, gan_lo, gan_span, device=device, conditional=False, return_synthetic=True
    )
    m_adv_wgan = _adv("AdvRisk_MLP_W5_WGAN_GP", X_adv_wgan, y_adv_wgan, **unw)

    set_transfer_seeds(SEED)
    cgan_adv, cgan_adv_hist = train_medical_cgan(X_tr, y_adv_tr, gan_lo, gan_span, device=device, epochs=gan_epochs)
    torch.save(
        {"generator_state_dict": cgan_adv.state_dict(), "gan_lo": gan_lo, "gan_span": gan_span},
        CKPT_DIR / "medical_cgan_best.pt",
    )
    X_adv_cgan, y_adv_cgan, X_syn_cgan = augment_minority_with_generator(
        X_tr, y_adv_tr, cgan_adv, gan_lo, gan_span, device=device, conditional=True, return_synthetic=True
    )
    m_adv_cgan = _adv("AdvRisk_MLP_W5_cGAN", X_adv_cgan, y_adv_cgan, **unw)
    _adv("AdvRisk_W2_HybridDrugNet", X_tr, y_adv_tr, build=_hyb_transfer, hybrid=True, **hyb_sched)

    # Does the downstream classifier treat synthetic minority vectors as a separate cluster?
    gan_diagnostics = {
        "n_synthetic_adverse": int(len(X_syn_cgan)),
        "cgan_adverse_real_vs_synthetic_auc": _real_vs_synthetic_auc(X_adv_min, X_syn_cgan),
        "wgan_adverse_real_vs_synthetic_auc": _real_vs_synthetic_auc(X_adv_min, X_syn_wgan),
        "cgan_positive_real_vs_synthetic_auc": _real_vs_synthetic_auc(X_tr[y_pos_tr == 0], X_syn_pos),
        "cgan_adverse_mean_p_on_synthetic": round(float(predict_proba(m_adv_cgan, X_syn_cgan[:20000], device).mean()), 4),
        "cgan_adverse_mean_p_on_real_test_positives": round(float(adv_test_probs["AdvRisk_MLP_W5_cGAN"][y_adv_te == 1].mean()), 4),
        "wgan_adverse_mean_p_on_synthetic": round(float(predict_proba(m_adv_wgan, X_syn_wgan[:20000], device).mean()), 4),
        "wgan_adverse_mean_p_on_real_test_positives": round(float(adv_test_probs["AdvRisk_MLP_W5_WGAN_GP"][y_adv_te == 1].mean()), 4),
    }

    # 10. Champion selection (validation ROC-AUC), checkpoints, CIs, thresholds, fairness
    best_name = max(pos_val_probs, key=lambda k: roc_auc_score(y_pos_va, pos_val_probs[k]))
    best_val_prob, best_test_prob = pos_val_probs[best_name], pos_test_probs[best_name]
    mlp_names = [k for k in torch_models if k.startswith("W5_ClinicalMLP")]
    best_mlp = best_name if best_name in mlp_names else max(mlp_names, key=lambda k: roc_auc_score(y_pos_va, pos_val_probs[k]))
    torch.save(
        {"model_state_dict": torch_models[best_mlp][0].state_dict(), "model_name": best_mlp},
        CKPT_DIR / "medical_mlp_best.pt",
    )
    if best_name != best_mlp and best_name in torch_models:
        torch.save(
            {"model_state_dict": torch_models[best_name][0].state_dict(), "model_name": best_name},
            CKPT_DIR / "medical_champion.pt",
        )
    adv_best = max(adv_val_probs, key=lambda k: roc_auc_score(y_adv_va, adv_val_probs[k]))

    champion_ci95 = bootstrap_clinical_ci(y_pos_te, best_test_prob, threshold=0.5, n_boot=400, seed=SEED)
    champion_ci95_dedup = bootstrap_clinical_ci(y_pos_te[clean_te], best_test_prob[clean_te], threshold=0.5, n_boot=400, seed=SEED)
    operating_points = select_clinical_operating_points(y_pos_va, best_val_prob, y_pos_te, best_test_prob)
    operating_points_dedup = select_clinical_operating_points(
        y_pos_va, best_val_prob, y_pos_te[clean_te], best_test_prob[clean_te]
    )
    adv_operating_points = select_clinical_operating_points(
        y_adv_va, adv_val_probs[adv_best], y_adv_te, adv_test_probs[adv_best]
    )

    sweep_df = threshold_sweep(y_pos_te, best_test_prob)
    sweep_df.to_csv(W6_RUNS_DIR / "threshold_analysis.csv", index=False)

    fairness_df, fairness_summary = subgroup_fairness_audit(
        y_pos_te, best_test_prob, conditions=data["test_df"]["condition"], years=data["test_df"]["year"],
        threshold=0.5, top_n=8, rare_max_support=50,
    )
    fairness_df.to_csv(W6_RUNS_DIR / "subgroup_fairness.csv", index=False)
    _, fairness_summary_dedup = subgroup_fairness_audit(
        y_pos_te[clean_te], best_test_prob[clean_te],
        conditions=data["test_df"]["condition"].to_numpy()[clean_te], years=data["test_df"]["year"].to_numpy()[clean_te],
        threshold=0.5, top_n=8, rare_max_support=50,
    )

    pos_dedup = {k: compute_clinical_metrics(y_pos_te[clean_te], p[clean_te]) for k, p in {**pos_test_probs, **abl_test_probs}.items()}
    adv_dedup = {k: compute_clinical_metrics(y_adv_te[clean_te], p[clean_te]) for k, p in adv_test_probs.items()}

    # 11. Integrated Gradients on the CHAMPION itself, over 1,000 non-duplicated test reviews
    interp_name = best_name if best_name in torch_models else best_mlp
    interp_model, interp_is_hybrid = torch_models[interp_name]
    interp_idx = np.where(clean_te)[0][:1000]
    X_int = X_te[interp_idx]
    d_int, c_int = (d_te[interp_idx], c_te[interp_idx]) if interp_is_hybrid else (None, None)
    ig_attr = compute_integrated_gradients(
        interp_model, X_int, device=device, drug_idx=d_int, cond_idx=c_int, is_hybrid=interp_is_hybrid, steps=50
    )
    n_chk = min(128, len(interp_idx))
    ig_residual = verify_ig_completeness(
        interp_model, X_int[:n_chk], ig_attr[:n_chk], device=device,
        drug_idx=None if d_int is None else d_int[:n_chk], cond_idx=None if c_int is None else c_int[:n_chk],
        is_hybrid=interp_is_hybrid,
    )
    train_cond_counts = data["train_df"]["condition"].value_counts()
    interp_summary = extract_interpretability_cases(
        model=interp_model,
        X=X_int,
        attributions=ig_attr,
        feature_names=fnames,
        y_true=y_pos_te[interp_idx],
        y_prob=pos_test_probs[interp_name][interp_idx],
        meta_df=data["test_df"].iloc[interp_idx].reset_index(drop=True),
        vectorizer=data["vectorizer"],
        svd=data["svd"],
        scaler=data["scaler"],
        device=device,
        drug_idx=d_int,
        cond_idx=c_int,
        is_hybrid=interp_is_hybrid,
        n_cases=15,
        condition_support=data["test_df"]["condition"].map(train_cond_counts).fillna(0).to_numpy()[interp_idx],
    )
    for case in interp_summary["qualitative_cases"] + interp_summary["structured_failure_modes"]:
        case["test_row_index"] = int(interp_idx[case["sample_index"]])
    interp_summary["ig_completeness_mae"] = round(float(ig_residual), 6)
    interp_summary["explained_model"] = interp_name
    with open(W6_RUNS_DIR / "interpretability_cases.json", "w", encoding="utf-8") as f:
        json.dump(interp_summary, f, indent=2)

    # 12. Tables, figures, and probability artifacts for checkpoint-free metric reproduction
    master_df = build_master_comparison_table(pos_results, adv_results, operating_points)
    master_df.to_csv(W6_RUNS_DIR / "master_w1_w6_comparison.csv", index=False)
    pd.DataFrame.from_dict(pos_results, orient="index").to_csv(W6_RUNS_DIR / "ablation_positive_outcome.csv")
    pd.DataFrame.from_dict(adv_results, orient="index").to_csv(W6_RUNS_DIR / "ablation_adverse_risk.csv")

    prob_arrays: dict[str, np.ndarray] = {f"pos__{k}": v.astype(np.float32) for k, v in {**pos_test_probs, **abl_test_probs}.items()}
    prob_arrays.update({f"adv__{k}": v.astype(np.float32) for k, v in adv_test_probs.items()})
    prob_arrays.update(
        y_pos_test=y_pos_te.astype(np.int8),
        y_adv_test=y_adv_te.astype(np.int8),
        test_duplicate_mask=dup_te,
        champion_val_prob=best_val_prob.astype(np.float32),
        y_pos_val=y_pos_va.astype(np.int8),
    )
    np.savez_compressed(W6_RUNS_DIR / "test_probabilities.npz", **prob_arrays)

    draw_transfer_architecture_diagram(W6_RUNS_DIR / "fig1_transfer_architecture.png")
    draw_clinical_evaluation_curves(y_pos_te, pos_test_probs, best_name, sweep_df, W6_RUNS_DIR / "fig2_clinical_evaluation_curves.png")
    draw_interpretability_fairness_ablation(
        interp_summary, fairness_df, adv_results, W6_RUNS_DIR / "fig3_interpretability_fairness_ablation.png"
    )

    wall_sec = round(time.time() - t0, 2)
    summary_payload: dict[str, Any] = {
        "dataset": "UCI ML Drug Review Dataset (jessicali9530/kuc-hackathon-winter-2018)",
        "device_used": f"{device} ({gpu_name})",
        "wall_time_sec": wall_sec,
        "split_counts": {
            "raw_official_train": int(len(X_tr) + len(X_va)),
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_va)),
            "test_samples": int(len(X_te)),
            "total_samples": int(len(X_tr) + len(X_va) + len(X_te)),
            "unique_train_drugs": int(data["n_drugs"] - 1),
            "unique_train_conditions": int(data["n_conditions"] - 1),
            "positive_outcome_prevalence_train": round(float(y_pos_tr.mean()), 4),
            "positive_outcome_prevalence_test": round(float(y_pos_te.mean()), 4),
            "adverse_risk_prevalence_train": round(float(y_adv_tr.mean()), 4),
            "adverse_risk_prevalence_test": round(float(y_adv_te.mean()), 4),
            "train_end_date": data["train_end_date"],
            "val_start_date": data["val_start_date"],
            "val_end_date": data["val_end_date"],
        },
        "duplicate_audit": {
            "test_rows_duplicated_in_train_val": int(dup_te.sum()),
            "test_duplicate_fraction": round(float(dup_te.mean()), 4),
            "dedup_test_samples": int(clean_te.sum()),
            "dedup_positive_prevalence": round(float(y_pos_te[clean_te].mean()), 4),
        },
        "transfer_diagnostics": {
            "w4_ae_matched_tensors": int(n_matched.get("ae", 0)),
            "w4_vae_matched_tensors": int(n_matched.get("vae", 0)),
            "w2_neumf_matched_tensors": int(n_matched.get("w2", 0)),
            "ig_completeness_mae": round(float(ig_residual), 6),
            "svd_explained_variance_ratio": round(float(data["svd_explained_variance_ratio"]), 4),
        },
        "best_model": best_name,
        "best_model_val_auc": round(float(roc_auc_score(y_pos_va, best_val_prob)), 4),
        "best_mlp_checkpoint_model": best_mlp,
        "adverse_best_model": adv_best,
        "champion_ci95": champion_ci95,
        "champion_ci95_dedup": champion_ci95_dedup,
        "positive_outcome_models": pos_results,
        "positive_outcome_models_dedup": pos_dedup,
        "positive_operating_points": operating_points,
        "positive_operating_points_dedup": operating_points_dedup,
        "adverse_risk_models": adv_results,
        "adverse_risk_models_dedup": adv_dedup,
        "adverse_operating_points": adv_operating_points,
        "seed_robustness": seed_robustness,
        "gan_diagnostics": gan_diagnostics,
        "subgroup_fairness_summary": fairness_summary,
        "subgroup_fairness_summary_dedup": fairness_summary_dedup,
        "validation_auc": {k: round(float(roc_auc_score(y_pos_va, v)), 4) for k, v in pos_val_probs.items()},
        "training_histories": {
            **histories,
            "cgan_positive": cgan_pos_hist[-5:],
            "wgan_gp_adverse": wgan_adv_hist[-5:],
            "cgan_adverse": cgan_adv_hist[-5:],
        },
    }
    with open(W6_RUNS_DIR / "medical_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"[W6] Completed in {wall_sec:.1f}s | Best model: {best_name}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Workshop 6 Medical Domain Adaptation Pipeline")
    parser.add_argument("--max-train-rows", type=int, default=None, help="Optional cap on train rows (None = full 161,297)")
    parser.add_argument("--max-test-rows", type=int, default=None, help="Optional cap on test rows (None = full 53,766)")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--gan-epochs", type=int, default=22)
    parser.add_argument("--extra-seeds", type=int, default=2, help="Additional seeds for the robustness study (0-2)")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Recompute reported metrics from saved artifacts, re-score the champion checkpoint, and redraw figures",
    )
    args = parser.parse_args()

    run_medical_pipeline(
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
        epochs=args.epochs,
        gan_epochs=args.gan_epochs,
        eval_only=args.eval_only,
        n_extra_seeds=args.extra_seeds,
    )


if __name__ == "__main__":
    main()
