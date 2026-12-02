# Cross-Domain Recommendation & Clinical Adaptation — Workshops 1 to 6

Machine Learning course project (Team 7, Universidad Distrital Francisco José de Caldas):
- **Workshop 1:** Exploratory data analysis (EDA), leak-free chronological splitting, feature engineering, and classical supervised baselines (Popularity, Bias, Item-Item kNN, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, and Logistic Regression).
- **Workshop 2:** Deep Collaborative Filtering (`HybridNeuMF` + `BiasedMatrixFactorization`) in PyTorch with two-phase Transfer Learning & Fine-Tuning, TensorBoard experiment tracking, held-out test set evaluation, and checkpoint verification.
- **Workshop 3:** Sequential Recommendation as a Markov Decision Process (`MovieLensRecEnv` in `Gymnasium`) with a Dueling Double Deep Q-Network (`D3QN`), hyperparameter/architecture search (flat MLP vs. slot-shared), a myopic `gamma = 0` ablation, and held-out test evaluation against Workshop 1 (FunkSVD) and Workshop 2 (HybridNeuMF) policies.
- **Workshop 4:** Unsupervised Representation Learning with Standard Autoencoders (`AE`), Variational Autoencoders (`beta-VAE` with $\beta \in \{0.5, 1.0, 4.0\}$ and KL annealing), and Denoising Autoencoders (`DAE`) for reconstruction analysis, anomaly detection, and 2D latent manifold comparison (`t-SNE`, `UMAP`, and Silhouette scores).
- **Workshop 5:** Generative Adversarial Networks (`Vanilla GAN`, `WGAN-GP`, and conditional `cGAN`) on 64-dimensional interaction profiles with tabular Fréchet distance, correlation preservation, mode-collapse diagnostics, and downstream classifier augmentation.
- **Workshop 6 (Capstone):** Medical Domain Adaptation & Clinical Integration on the **UCI ML Drug Review Dataset** (`N = 215,063` patient reviews across `3,295` drugs and `782` conditions), transferring MovieLens 32M checkpoints (`W2 HybridNeuMF`, `W4 AE/VAE`, and `W5 cGAN/WGAN-GP`) into leak-free 64-D clinical outcome (`rating >= 7.0`) and pharmacovigilance adverse-risk (`rating <= 3.0`) predictors with validation-tuned operating points, Decision Curve Analysis, analytical SVD-to-token Integrated Gradients, subgroup/rare-disease fairness audits, and the IEEE capstone paper (`group7_medical_final_report.pdf`).

---

## Repository Structure

```text
Machine_Learning/
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Loading, subsampling, temporal split (Local & Colab/Drive) + W3 RL cache (--w3)
│   ├── features.py        # Leak-free feature engineering (user/item stats, biases, genres, movie age)
│   ├── baselines.py       # Workshop 1 baselines (regression, classification, ranking) + W3 RL policies
│   ├── model.py           # Workshop 2 PyTorch architectures (BiasedMatrixFactorization & HybridNeuMF)
│   ├── train.py           # Workshop 2 HybridNeuMF training (--w2) and Workshop 3 D3QN training (--w3)
│   ├── evaluate.py        # Workshop 2 evaluation (--w2), W2 slot scoring (--build-w2-scores), and W3 evaluation (--w3)
│   ├── test_model.py      # Workshop 2 checkpoint loader (checkpoints/model_best.pt) and inference script
│   ├── env.py             # Workshop 3 Gymnasium environment (MovieLensRecEnv) and random-policy diagnostics
│   ├── agent.py           # Workshop 3 Dueling Double DQN (flat and slot-shared) and replay buffer
│   ├── autoencoder.py     # Workshop 4 architectures (StandardAutoencoder, VariationalAutoencoder, DenoisingAE)
│   ├── train_ae.py        # Workshop 4 training pipeline (z_dim ablation, AE, DAE, and beta-VAE sweep)
│   ├── evaluate_ae.py     # Workshop 4 reconstruction quality, sample panels, and anomaly detection ROC-AUC
│   ├── analyze_latent.py  # Workshop 4 latent space visualization (t-SNE, UMAP) and Silhouette analysis
│   ├── gan.py             # Workshop 5 Vanilla GAN, WGAN-GP, and Conditional GAN architectures
│   ├── medical_preprocessing.py # Workshop 6 UCI Drug Review auto-download, negation TF-IDF SVD & leak-free 64-D features
│   ├── medical_metrics.py # Workshop 6 Sens/Spec/PPV/NPV, ECE, Decision Curve Net Benefit, thresholds & fairness
│   ├── transfer.py        # Workshop 6 W1-W5 transfer learning (AE/VAE, HybridDrugNet, cGAN/WGAN-GP balancing)
│   ├── interpretability.py # Workshop 6 Integrated Gradients, analytical SVD-to-token saliency & failure modes
│   └── evaluate_medical.py # Workshop 6 end-to-end training/evaluation CLI (--eval-only) and IEEE figures
├── notebooks/
│   ├── eda.ipynb                          # Workshop 1 EDA notebook with visualizations and statistical analysis
│   ├── w3_reinforcement_learning.ipynb    # Workshop 3 read-only results and trajectory walkthrough
│   └── w6_colab_training.ipynb            # Workshop 6 executed Google Colab Tesla T4 training notebook
├── data/
│   ├── splits.json                # Reproducible train/validation/test split indices and metadata (SEED = 42)
│   ├── dataset_stats.json         # Workshop 3 cohort, split, and RL session statistics
│   ├── movie_lookup.json          # Workshop 3 movie titles and genres lookup
│   ├── processed_cache.npz        # Workshop 3 RL sessions, candidate slates, and FunkSVD features
│   └── w2_candidate_scores.npz    # Workshop 2 HybridNeuMF scores for Workshop 3 candidate slots
├── dataSet/               # Raw MovieLens 32M & UCI Drug Review CSV files (auto-provisioned via kagglehub)
├── checkpoints/
│   ├── model_best.pt              # Workshop 2 best HybridNeuMF checkpoint
│   ├── agent_best.pt              # Workshop 3 best Dueling Double DQN checkpoint
│   ├── bandit_gamma0.pt           # Workshop 3 myopic ablation checkpoint (gamma = 0)
│   ├── ae_best.pt                 # Workshop 4 best Standard & Denoising Autoencoder checkpoint
│   ├── vae_best.pt                # Workshop 4 best Variational Autoencoder (beta-VAE) checkpoint
│   ├── medical_mlp_best.pt        # Workshop 6 champion ClinicalMLP (positive_outcome; `model_name` stored inside)
│   ├── medical_adverse_mlp_best.pt # Workshop 6 cost-sensitive adverse_risk ClinicalMLP
│   ├── medical_ae_transferred.pt  # Workshop 6 medical-pretrained (domain-adaptive) AE after two-phase fine-tuning
│   ├── medical_hybrid_best.pt     # Workshop 6 transferred W2->Medical HybridDrugNet checkpoint
│   └── medical_cgan_best.pt       # Workshop 6 conditional GAN generator for adverse_risk balancing
├── runs/
│   ├── ...                # Workshop 1 & 2 logs, tables, and diagnostic plots
│   ├── workshop3/         # Workshop 3 TensorBoard logs, metrics JSONs, and diagnostic/evaluation figures
│   ├── workshop4/         # Workshop 4 TensorBoard logs, learning curves, reconstructions, ROC, and t-SNE/UMAP plots
│   ├── workshop5/         # Workshop 5 GAN training diagnostics, synthetic grids, and augmentation results
│   └── workshop6/         # Workshop 6 clinical metrics JSON, interpretability cases, CSVs, and IEEE figures
├── docs/
│   ├── w5/                # Workshop 5 LaTeX report sources
│   └── w6/                # Workshop 6 IEEEtran LaTeX sources (`main.tex`, `bibliography.bib`, `figures/`)
├── tests/
│   └── test_workshop6.py  # 20 automated unit, integration, and acceptance/compliance tests
├── requirements.txt       # Pinned virtual environment dependencies
└── README.md
```

---

## Dataset Setup (Local & Google Colab / Drive)

**MovieLens 32M** (GroupLens Research, University of Minnesota).
- **Local setup:** Extract `ml-32m.zip` into `dataSet/` (`ratings.csv`, `movies.csv`, `tags.csv`, `links.csv`).
- **Google Colab + Google Drive setup:** `src/data_loader.py` automatically resolves `/content/drive/MyDrive/ml-32m` when Google Drive is mounted in Colab:

```python
from google.colab import drive
drive.mount("/content/drive")
```

---

## Workshop 6 — Medical Domain Adaptation & Clinical Integration (Capstone)

Workshop 6 adapts our MovieLens 32M models (`W1`–`W5`) to the clinical domain on the **[UCI ML Drug Review Dataset](https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018/data)** (`161,297` official training rows chronologically split at `2017-02-08` into `137,102` train + `24,195` validation, and `53,766` held-out test reviews = `215,063` total reviews across `3,295` drugs and `782` medical conditions). The reported run took `1524.9s` on an **NVIDIA GeForce GTX 1650** (`python -m src.evaluate_medical --epochs 18 --gan-epochs 22 --extra-seeds 2`); `notebooks/w6_colab_training.ipynb` runs the same command on a Colab T4. The IEEE paper sources live in `docs/w6/`; the compiled PDF (`group7_medical_final_report.pdf`) is submitted through the course platform and is not versioned.

**Duplicate-review audit.** Drugs.com republishes the same review under brand and generic names, so `32,216` of the `53,766` official test reviews (`59.9%`) have an exact textual twin in train/validation. Every metric is therefore reported on the full test set and on the `21,550`-review de-duplicated subset (`*_dedup` keys in `runs/workshop6/medical_metrics_summary.json`).

### Dataset Provisioning
`src/medical_preprocessing.py` automatically locates `dataSet/drugsComTrain_raw.csv` and `dataSet/drugsComTest_raw.csv` or downloads them via `kagglehub` (`jessicali9530/kuc-hackathon-winter-2018`):

```bash
python -c "from src.medical_preprocessing import ensure_drug_dataset; print(ensure_drug_dataset())"
```

### Reproduction Commands

1. **Reproduce every reported metric without retraining (`--eval-only`):** recomputes all test metrics from `runs/workshop6/test_probabilities.npz` and compares them with `medical_metrics_summary.json`, re-fits the deterministic preprocessing and re-scores `checkpoints/medical_mlp_best.pt`, and redraws Figures 1–3.

```bash
python -m src.evaluate_medical --eval-only
```

2. **Full cross-workshop training, ablations, W5 `cGAN`/`WGAN-GP` balancing, Integrated Gradients & fairness audit:**

```bash
python -m src.evaluate_medical
```

3. **Run the 20-test unit, integration, and IEEE compliance suite (`pytest`):**

```bash
pytest tests/test_workshop6.py -v
```

### Summary of Held-Out Clinical Test Results

`AUC` = full official test set (`N = 53,766`); `AUC-D` = de-duplicated subset (`N = 21,550`); other metrics on the full test set at `t = 0.5` unless noted.

| Model / Clinical Mode | Task | Thr. | Sens. | Spec. | PPV | NPV | AUC | AUC-D | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W1_LogisticRegression` | `positive_outcome` (`>=7`) | 0.500 | 0.7328 | 0.7885 | 0.8701 | 0.6041 | 0.8390 | 0.8311 | 0.1216 |
| `W1_HistGradientBoosting` | `positive_outcome` | 0.500 | 0.7591 | 0.8042 | 0.8823 | 0.6332 | 0.8643 | 0.8460 | 0.1097 |
| `W4_MovieLens_AE_Frozen` | `positive_outcome` | 0.500 | 0.6110 | 0.7250 | 0.8112 | 0.4908 | 0.7311 | 0.7252 | 0.1438 |
| `W4_MovieLens_AE_FineTuned` | `positive_outcome` | 0.500 | 0.7433 | 0.8221 | 0.8899 | 0.6235 | 0.8672 | 0.8567 | 0.1159 |
| `W4_RandomInit_AE_FineTuned` (control) | `positive_outcome` | 0.500 | 0.7460 | 0.8230 | 0.8907 | 0.6263 | 0.8686 | 0.8575 | 0.1158 |
| `W2_HybridDrugNet_Transferred` | `positive_outcome` | 0.500 | 0.7316 | 0.8285 | 0.8919 | 0.6148 | 0.8613 | 0.8516 | 0.1171 |
| `W2_HybridDrugNet_Scratch` (control) | `positive_outcome` | 0.500 | 0.7375 | 0.8208 | 0.8884 | 0.6179 | 0.8606 | 0.8512 | 0.1184 |
| **`W5_ClinicalMLP_Unweighted` (champion)** | `positive_outcome` | 0.500 | 0.8761 | 0.6854 | 0.8434 | 0.7409 | 0.8783 | **0.8664** | **0.0083** |
| Champion screening mode | `positive_outcome` | 0.305 | **0.9514** | 0.4802 | 0.7797 | 0.8363 | 0.8783 | 0.8664 | 0.0083 |
| `Ablation_NoUsefulCount_MLP` (deployable) | `positive_outcome` | 0.500 | 0.8849 | 0.6523 | 0.8311 | 0.7456 | 0.8679 | 0.8574 | 0.0067 |
| `AdvRisk_MLP_CostSensitive` | `adverse_risk` (`<=3`, 22%) | 0.500 | **0.8584** | 0.7407 | 0.4831 | **0.9488** | 0.8840 | 0.8765 | 0.1792 |
| `AdvRisk_MLP_W5_cGAN` | `adverse_risk` | 0.500 | 0.5096 | 0.9414 | 0.7106 | 0.8718 | 0.8843 | 0.8759 | 0.0064 |

Three-seed de-duplicated AUC: MovieLens-initialized AE `0.8569 ± 0.0001` vs. random-init AE `0.8572 ± 0.0003`; transferred HybridDrugNet `0.8507 ± 0.0011` vs. scratch `0.8513 ± 0.0003`; champion `0.8657 ± 0.0009`. A classifier two-sample test separates W5 cGAN / WGAN-GP synthetic minority vectors from real ones with ROC-AUC `1.0000` / `0.9997` (`gan_diagnostics` in the summary JSON).

---

## Workshop 5 — Reproduction Commands (Generative Adversarial Networks)

Workshop 5 trains a **tabular GAN** on the 64-dimensional leak-free interaction profiles reused from Workshop 4 (same chronological split and `SEED = 42`), compares a **Vanilla GAN** against a **WGAN-GP**, adds an optional **conditional GAN (cGAN)** on the `like` label, evaluates generation quality with domain-specific metrics, and runs a **data augmentation experiment** on a downstream `like` classifier. All Workshop 5 code lives in `src/` with a `*gan*` naming convention and a `"""Workshop 5 ..."""` docstring; all artifacts follow the same convention as Workshops 2–4 (`checkpoints/gan_*.pt`, `runs/workshop5/`).

1. **Verify GAN, Critic, and cGAN architectures (`src/gan.py`):**

```bash
.venv/bin/python -m src.gan
```

2. **Train the Vanilla GAN (BCE, label smoothing `0.9`, Adam `lr = 2e-4`) and the WGAN-GP (critic 5:1, gradient penalty `λ = 10`) (`src/train_gan.py`):**

```bash
.venv/bin/python -m src.train_gan
```

Saves `checkpoints/gan_vanilla_best.pt`, `checkpoints/gan_wgan_best.pt`, TensorBoard logs and per-epoch samples in `runs/workshop5/`.

3. **Train the optional conditional GAN (cGAN) on the `like` label (`src/cgan.py`):**

```bash
.venv/bin/python -m src.cgan
```

Saves `checkpoints/cgan_best.pt`.

4. **Evaluate generation quality (tabular Fréchet distance, correlation preservation, diversity / mode-collapse diagnostics) (`src/evaluate_gan.py`):**

```bash
.venv/bin/python -m src.evaluate_gan
```

Generates `runs/workshop5/gan_quality_metrics.json`.

5. **Generate synthetic samples and real-vs-generated figures (`src/generate_samples.py`):**

```bash
.venv/bin/python -m src.generate_samples
```

Generates `runs/workshop5/grid_real_vs_*.png`, `runs/workshop5/feature_dist_*.png`, and `runs/workshop5/pca_real_vs_generated.png`.

6. **Run the data augmentation experiment (real / real+vanilla / real+WGAN-GP / real+cGAN) and build the cumulative W1–W5 table (`src/augment_and_retrain.py`, `src/cumulative_table.py`):**

```bash
.venv/bin/python -m src.augment_and_retrain
.venv/bin/python -m src.cumulative_table
```

Generates `runs/workshop5/augmentation_results.json` and `runs/workshop5/cumulative_comparison.csv`.

> **Downstream model note:** the augmentation experiment uses a tabular `like` classifier over the 64-D vectors (not Workshop 2's `HybridNeuMF`, which consumes user/item *indices* and cannot ingest synthetic feature vectors). This follows the Frid-Adar et al. (2018) augmentation pipeline (train GAN → generate synthetic → augment downstream classifier → measure gain).

> **GPU note:** training 100+ epochs for three GANs is slow on CPU. The code auto-selects CUDA when available; for fast full runs use a GPU (e.g. Kaggle). See `notebooks/w5_gan.ipynb` for a detailed step-by-step Kaggle guide.

---

## Workshop 4 — Reproduction Commands (Autoencoders & VAEs)

1. **Verify AE and VAE architectures (`src/autoencoder.py`):**

```bash
.venv/bin/python -m src.autoencoder
```

2. **Train Standard AE (`z_dim` $\in \{8, 16, 32\}$), Denoising AE, and $\beta$-VAE ($\beta \in \{0.5, 1.0, 4.0\}$) (`src/train_ae.py`):**

```bash
.venv/bin/python -m src.train_ae
```

Saves `checkpoints/ae_best.pt`, `checkpoints/vae_best.pt`, and learning curves in `runs/workshop4/w4_learning_curves.png`.

3. **Evaluate Reconstruction Quality and Unsupervised Anomaly Detection (`src/evaluate_ae.py`):**

```bash
.venv/bin/python -m src.evaluate_ae
```

Generates `runs/workshop4/reconstruction_samples.png`, `runs/workshop4/anomaly_detection_roc.png`, and the cumulative comparison table across Workshops 1, 2, and 4 (`runs/workshop4/cumulative_comparison.csv`).

4. **Analyze Latent Space with t-SNE, UMAP, and Silhouette Scores (`src/analyze_latent.py`):**

```bash
.venv/bin/python -m src.analyze_latent
```

Generates `runs/workshop4/latent_space_tsne_umap.png` and `runs/workshop4/latent_separability_metrics.csv`.

---

## Workshop 3 — Reproduction Commands (Reinforcement Learning — D3QN)

1. **Build the Workshop 3 RL session cache and Workshop 2 candidate scores (`src/data_loader.py`, `src/evaluate.py`):**

```bash
.venv/bin/python -m src.data_loader --w3
.venv/bin/python -m src.evaluate --build-w2-scores
```

Saves `data/processed_cache.npz`, `data/movie_lookup.json`, `data/dataset_stats.json`, and `data/w2_candidate_scores.npz`.

2. **Validate `MovieLensRecEnv` with 100 random-policy episodes (`src/env.py`):**

```bash
.venv/bin/python -m src.env
```

Generates `runs/workshop3/random_diagnostics.json` and `runs/workshop3/fig2_random_policy_diagnostics.png`.

3. **Train D3QN grid search, champion, and $\gamma = 0$ ablation (`src/train.py`):**

```bash
.venv/bin/python -m src.train --w3
```

Saves `checkpoints/agent_best.pt`, `checkpoints/bandit_gamma0.pt`, TensorBoard logs in `runs/workshop3/`, and `runs/workshop3/training_logs.json`.

4. **Evaluate on held-out test sessions ($K \in \{10, 20\}$) against Workshop 1/2 baselines and generate Figures 3–7 (`src/evaluate.py`):**

```bash
.venv/bin/python -m src.evaluate --w3
```

Generates `runs/workshop3/metrics_summary.json` and `runs/workshop3/fig3_*.png` through `runs/workshop3/fig7_*.png`.

---

## Workshop 2 — Reproduction Commands (Deep Collaborative Filtering)

```bash
.venv/bin/python -m src.model
.venv/bin/python -m src.train --w2
.venv/bin/python -m src.evaluate --w2
.venv/bin/python -m src.test_model
```

---

## Workshop 1 — Reproduction Commands (EDA & Baselines)

```bash
.venv/bin/python -m src.data_loader
.venv/bin/python -m src.baselines
```

Add `--funksvd` to `src.baselines` to also train the biased matrix factorization model (`FunkSVD`, $k = 50$).
