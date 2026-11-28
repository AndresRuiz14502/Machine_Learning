# Workshop 6 — Medical Domain Adaptation & Clinical Integration (UCI ML Drug Review Dataset)

Machine Learning course project (Team 7, Universidad Distrital Francisco José de Caldas).
This directory adapts the Workshops 1–5 codebase (originally built for MovieLens 32M) to the **UCI ML Drug Review Dataset** (`drugsComTrain_raw.csv` and `drugsComTest_raw.csv`) following the requirements in `Workshop_6.pdf`.

---

## Dataset Setup

- **Dataset:** UCI ML Drug Review Dataset (`dataSet/drugsComTrain_raw.csv` — 161,297 reviews; `dataSet/drugsComTest_raw.csv` — 53,766 reviews).
- **Schema:** `uniqueID`, `drugName`, `condition`, `review`, `rating` (1–10), `date`, `usefulCount`.
- **Clinical Targets:**
  - `positive_outcome`: binary clinical efficacy/satisfaction (`rating >= 7` vs `rating < 7`).
  - `adverse_risk`: severe dissatisfaction / adverse response flag (`rating <= 3`).

---

## Workshop 6 Modules (`src/`)

- `src/medical_preprocessing.py`: HTML unescaping, corrupted `condition` cleaning, leak-free chronological train/val split (keeping `drugsComTest_raw.csv` as held-out test), leak-free 64-D clinical feature matrix (48 TF-IDF SVD + 8 drug/condition/temporal stats + 8 top-condition indicators), class-weight computation, and minority oversampling with medical-safe Gaussian jitter.
- `src/medical_metrics.py`: Clinical evaluation metrics (Sensitivity, Specificity, PPV, NPV, Balanced Accuracy, AUC-ROC, PR-AUC, Brier Score, Expected Calibration Error, Net Benefit), decision threshold sweep, and subgroup fairness audit across medical conditions.
- `src/transfer.py`: Domain transfer implementations from W2–W5:
  - `ClinicalMLP` (adapted from W5 `LikeClassifier` over 64-D vectors)
  - `TransferredAEClassifier` (reusing W4 `StandardAutoencoder` encoder with frozen feature-reuse and fine-tuned modes)
  - `HybridDrugNet` (adapted from W2 `HybridNeuMF` for `(drug_idx, condition_idx, 64-D features)`)
- `src/interpretability.py`: Input × Gradient saliency, Integrated Gradients feature attribution, qualitative patient case summaries, and high-confidence failure mode extraction (false positives / false negatives).
- `src/evaluate_medical.py`: End-to-end evaluation, ablations, threshold tradeoff plots, subgroup fairness CSVs, and interpretability reports in `runs/workshop6/`.

---

## Reproduction Commands

1. **Run Workshop 6 unit & integration tests:**

```bash
.venv/bin/python -m unittest tests/test_workshop6.py -v
```

2. **Run the Workshop 6 medical evaluation & ablation pipeline:**

```bash
.venv/bin/python -m src.evaluate_medical --max-train-rows 40000 --max-test-rows 15000 --epochs 10
```

Outputs are saved to `runs/workshop6/` (`medical_metrics_summary.json`, `ablation_comparison.csv`, `threshold_analysis.csv`, `subgroup_fairness.csv`, `interpretability_cases.json`, `global_feature_attribution.png`, `threshold_tradeoff.png`) and checkpoints to `checkpoints/`.
