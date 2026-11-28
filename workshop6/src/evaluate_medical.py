"""Workshop 6 — Comprehensive Medical Evaluation & Domain Transfer Pipeline.

Runs end-to-end medical preprocessing, domain transfer experiments (W2/W4/W5 -> UCI Drug Review),
ablations (scratch vs transfer, unweighted vs class-balanced), clinical threshold analysis,
subgroup fairness audit, and interpretability generation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.interpretability import (
    compute_integrated_gradients,
    extract_interpretability_cases,
    plot_global_feature_attribution,
)
from src.medical_metrics import (
    compute_clinical_metrics,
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
    predict_proba,
    pretrain_medical_autoencoder,
    train_medical_classifier,
)

W6_RUNS_DIR = PROJECT_ROOT / "runs" / "workshop6"
CKPT_DIR = PROJECT_ROOT / "checkpoints"


def _plot_threshold_tradeoff(sweep_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sweep_df["threshold"], sweep_df["sensitivity"], marker="o", label="Sensitivity (Recall)")
    ax.plot(sweep_df["threshold"], sweep_df["specificity"], marker="s", label="Specificity")
    ax.plot(sweep_df["threshold"], sweep_df["ppv"], marker="^", label="PPV (Precision)")
    ax.plot(sweep_df["threshold"], sweep_df["npv"], marker="d", label="NPV")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Clinical Metric Score")
    ax.set_title("Workshop 6 — Clinical Operating Point Tradeoff")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_medical_evaluation(
    max_train_rows: int | None = 40_000,
    max_test_rows: int | None = 15_000,
    epochs: int = 10,
    target_col: str = "positive_outcome",
) -> dict:
    """Execute the full Workshop 6 medical adaptation & evaluation suite."""
    W6_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[evaluate_medical] Device={device} | target={target_col}")
    data = prepare_medical_datasets(
        target_col=target_col,
        max_train_rows=max_train_rows,
        max_test_rows=max_test_rows,
        seed=SEED,
    )
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    # Balanced + medical-augmented training set
    X_tr_bal, y_tr_bal = balance_and_augment_medical_data(X_tr, y_tr, strategy="oversample_jitter", seed=SEED)

    # Pretrain W4 StandardAutoencoder on medical 64-D features for domain transfer
    ae_pretrained = pretrain_medical_autoencoder(X_tr, device=device, z_dim=16, epochs=max(4, epochs // 2))
    ae_ckpt_path = CKPT_DIR / "medical_ae_pretrained.pt"
    torch.save({"model_state": ae_pretrained.state_dict()}, ae_ckpt_path)

    results = {}
    probs_map = {}

    # 1. Scratch ClinicalMLP (unweighted, unbalanced - ablation baseline)
    m_scratch_raw = ClinicalMLP(in_dim=FEATURE_DIM)
    m_scratch_raw, _ = train_medical_classifier(
        m_scratch_raw, X_tr, y_tr, X_va, y_va, device, use_class_weights=False, epochs=epochs
    )
    p_raw = predict_proba(m_scratch_raw, X_te, device)
    results["ClinicalMLP_Scratch_Unweighted"] = compute_clinical_metrics(y_te, p_raw, threshold=0.5)
    probs_map["ClinicalMLP_Scratch_Unweighted"] = p_raw

    # 2. Scratch ClinicalMLP (class-weighted + balanced augmentation)
    m_scratch_bal = ClinicalMLP(in_dim=FEATURE_DIM)
    m_scratch_bal, _ = train_medical_classifier(
        m_scratch_bal, X_tr_bal, y_tr_bal, X_va, y_va, device, use_class_weights=True, epochs=epochs
    )
    p_bal = predict_proba(m_scratch_bal, X_te, device)
    results["ClinicalMLP_Balanced"] = compute_clinical_metrics(y_te, p_bal, threshold=0.5)
    probs_map["ClinicalMLP_Balanced"] = p_bal
    torch.save({"model_state": m_scratch_bal.state_dict()}, CKPT_DIR / "medical_mlp_best.pt")

    # 3. W4 Transfer: Feature Reuse (frozen encoder)
    m_ae_frozen = TransferredAEClassifier(input_dim=FEATURE_DIM, z_dim=16, freeze_encoder=True)
    m_ae_frozen.load_pretrained_encoder(ae_ckpt_path, device)
    m_ae_frozen, _ = train_medical_classifier(
        m_ae_frozen, X_tr, y_tr, X_va, y_va, device, use_class_weights=True, epochs=epochs
    )
    p_frozen = predict_proba(m_ae_frozen, X_te, device)
    results["W4_AE_FeatureReuse_Frozen"] = compute_clinical_metrics(y_te, p_frozen, threshold=0.5)
    probs_map["W4_AE_FeatureReuse_Frozen"] = p_frozen

    # 4. W4 Transfer: Fine-Tuning (unfrozen encoder)
    m_ae_ft = TransferredAEClassifier(input_dim=FEATURE_DIM, z_dim=16, freeze_encoder=False)
    m_ae_ft.load_pretrained_encoder(ae_ckpt_path, device)
    m_ae_ft, _ = train_medical_classifier(
        m_ae_ft, X_tr, y_tr, X_va, y_va, device, use_class_weights=True, epochs=epochs, lr=5e-4
    )
    p_ft = predict_proba(m_ae_ft, X_te, device)
    results["W4_AE_FineTuned"] = compute_clinical_metrics(y_te, p_ft, threshold=0.5)
    probs_map["W4_AE_FineTuned"] = p_ft
    torch.save({"model_state": m_ae_ft.state_dict()}, CKPT_DIR / "medical_ae_finetuned.pt")

    # 5. W2 Architecture Modification: HybridDrugNet (drug + condition embeddings + 64-D features)
    m_hybrid = HybridDrugNet(n_drugs=data["n_drugs"], n_conditions=data["n_conditions"], feature_dim=FEATURE_DIM)
    m_hybrid, _ = train_medical_classifier(
        m_hybrid,
        X_tr,
        y_tr,
        X_va,
        y_va,
        device,
        drug_train=data["drug_idx_train"],
        cond_train=data["cond_idx_train"],
        drug_val=data["drug_idx_val"],
        cond_val=data["cond_idx_val"],
        use_class_weights=True,
        epochs=epochs,
        is_hybrid=True,
    )
    p_hybrid = predict_proba(
        m_hybrid, X_te, device, data["drug_idx_test"], data["cond_idx_test"], is_hybrid=True
    )
    results["W2_HybridDrugNet"] = compute_clinical_metrics(y_te, p_hybrid, threshold=0.5)
    probs_map["W2_HybridDrugNet"] = p_hybrid
    torch.save({"model_state": m_hybrid.state_dict()}, CKPT_DIR / "medical_hybrid_best.pt")

    # Select best 64-D tabular model for threshold, fairness, and interpretability
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_prob = probs_map[best_name]

    sweep_df = threshold_sweep(y_te, best_prob)
    sweep_df.to_csv(W6_RUNS_DIR / "threshold_analysis.csv", index=False)
    _plot_threshold_tradeoff(sweep_df, W6_RUNS_DIR / "threshold_tradeoff.png")

    fairness_df, fairness_summary = subgroup_fairness_audit(
        y_te, best_prob, data["test_df"]["condition"], threshold=0.5, top_n=10, min_count=50
    )
    fairness_df.to_csv(W6_RUNS_DIR / "subgroup_fairness.csv", index=False)

    comp_df = pd.DataFrame.from_dict(results, orient="index")
    comp_df.index.name = "model"
    comp_df.to_csv(W6_RUNS_DIR / "ablation_comparison.csv")

    # Interpretability on 500 test samples using ClinicalMLP_Balanced
    n_interp = min(500, len(X_te))
    ig_attr = compute_integrated_gradients(m_scratch_bal, X_te[:n_interp], device=device, steps=20)
    interp_summary = extract_interpretability_cases(
        ig_attr,
        data["feature_names"],
        y_te[:n_interp],
        p_bal[:n_interp],
        data["test_df"].iloc[:n_interp],
        n_cases=15,
    )
    plot_global_feature_attribution(
        ig_attr, data["feature_names"], W6_RUNS_DIR / "global_feature_attribution.png"
    )
    with open(W6_RUNS_DIR / "interpretability_cases.json", "w", encoding="utf-8") as f:
        json.dump(interp_summary, f, indent=2)

    summary_payload = {
        "dataset": "UCI ML Drug Review Dataset",
        "target_col": target_col,
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_va)),
        "test_samples": int(len(X_te)),
        "best_model": best_name,
        "models": results,
        "subgroup_fairness_summary": fairness_summary,
    }
    with open(W6_RUNS_DIR / "medical_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("[evaluate_medical] Results summary:")
    print(comp_df[["sensitivity", "specificity", "ppv", "npv", "f1", "roc_auc", "ece"]].to_string())
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Workshop 6 Medical Domain Adaptation Evaluation")
    parser.add_argument("--max-train-rows", type=int, default=40_000)
    parser.add_argument("--max-test-rows", type=int, default=15_000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--target", choices=["positive_outcome", "adverse_risk"], default="positive_outcome")
    args = parser.parse_args()
    run_medical_evaluation(
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
        epochs=args.epochs,
        target_col=args.target,
    )


if __name__ == "__main__":
    main()
