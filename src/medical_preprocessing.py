"""Workshop 6 — Medical Data Handling and Leak-Free 64-D Clinical Preprocessing.

Prepares the UCI ML Drug Review Dataset (drugsComTrain_raw.csv: 161,297 reviews;
drugsComTest_raw.csv: 53,766 reviews) for domain transfer from Workshops 1-5:
  - Automatic Kaggle dataset provisioning via `kagglehub` when running on clean VMs (Colab)
  - HTML entity decoding, drug-name normalization, and corrupted `condition` filtering
  - Strict chronological train/validation split (keeping official test set 100% untouched)
  - Leak-free 64-D clinical feature matrix (48 negation-preserving TF-IDF SVD components +
    8 shrunk Bayesian pharmacological/engagement priors + 8 clinical cohort indicators)
  - Dual clinical targets: `positive_outcome` (rating >= 7) and `adverse_risk` (rating <= 3)
  - StandardScaler normalization (for discriminative/AE models) and [-1, 1] min-max scaling
    (for Workshop 5 WGAN-GP and cGAN synthetic minority generation)
"""

from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURE_DIM = 64
SVD_DIM = 48
POSITIVE_RATING_THRESHOLD = 7.0
ADVERSE_RATING_THRESHOLD = 3.0
PRIOR_SHRINKAGE = 10.0
KAGGLE_DATASET_SLUG = "jessicali9530/kuc-hackathon-winter-2018"

_CORRUPTED_COND_RE = re.compile(r"users found this comment helpful|<span", re.IGNORECASE)

# Preserve clinical negation, dosage, and severity modifiers stripped by default stop-word lists
_CLINICAL_KEEP_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nothing",
    "neither",
    "without",
    "cannot",
    "less",
    "more",
    "most",
    "very",
    "after",
    "before",
    "against",
    "off",
    "over",
    "under",
    "few",
    "only",
}
CLINICAL_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) - _CLINICAL_KEEP_WORDS)


def ensure_drug_dataset(data_dir: Path | None = None, auto_download: bool = True) -> Path:
    """Locate or automatically download drugsComTrain_raw.csv and drugsComTest_raw.csv."""
    candidate_dirs: list[Path] = []
    if data_dir is not None:
        candidate_dirs.append(Path(data_dir))
    candidate_dirs.extend(
        [
            PROJECT_ROOT / "dataSet",
            PROJECT_ROOT.parent / "dataSet",
            Path("dataSet"),
        ]
    )
    for folder in candidate_dirs:
        if (folder / "drugsComTrain_raw.csv").is_file() and (folder / "drugsComTest_raw.csv").is_file():
            return folder

    if not auto_download:
        raise FileNotFoundError(
            "drugsComTrain_raw.csv and drugsComTest_raw.csv not found in dataSet/."
        )

    import kagglehub

    dl_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    target_dir = Path(data_dir) if data_dir is not None else (PROJECT_ROOT / "dataSet")
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("drugsComTrain_raw.csv", "drugsComTest_raw.csv"):
        matches = list(dl_dir.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Downloaded archive at {dl_dir} is missing {name}.")
        shutil.copy2(matches[0], target_dir / name)
    return target_dir


def _clean_text(series: pd.Series) -> pd.Series:
    """Decode HTML entities, strip surrounding quotes, and collapse whitespace."""
    return (
        series.fillna("")
        .astype(str)
        .map(html.unescape)
        .str.strip()
        .str.strip('"')
        .str.replace(r"\s+", " ", regex=True)
    )


def _clean_condition(series: pd.Series) -> pd.Series:
    """Normalize clinical condition names and filter scraping artifacts."""
    cleaned = _clean_text(series)
    is_corrupted = (cleaned == "") | cleaned.str.contains(_CORRUPTED_COND_RE, na=True)
    return cleaned.where(~is_corrupted, "Unknown")


def _clean_drug_name(series: pd.Series) -> pd.Series:
    """Normalize drug identifiers consistently across train and test records."""
    return _clean_text(series).str.title()


def load_raw_drug_reviews(
    data_dir: Path | None = None,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    clinical_cleaning: bool = True,
    seed: int = SEED,
    auto_download: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official UCI ML Drug Review train and test splits."""
    resolved_dir = ensure_drug_dataset(data_dir=data_dir, auto_download=auto_download)
    train_df = pd.read_csv(resolved_dir / "drugsComTrain_raw.csv")
    test_df = pd.read_csv(resolved_dir / "drugsComTest_raw.csv")

    if max_train_rows is not None and max_train_rows < len(train_df):
        train_df = train_df.sample(n=max_train_rows, random_state=seed).reset_index(drop=True)
    if max_test_rows is not None and max_test_rows < len(test_df):
        test_df = test_df.sample(n=max_test_rows, random_state=seed).reset_index(drop=True)

    for df in (train_df, test_df):
        if clinical_cleaning:
            df["drugName"] = _clean_drug_name(df["drugName"])
            df["condition"] = _clean_condition(df["condition"])
            df["review"] = _clean_text(df["review"])
        else:
            df["drugName"] = df["drugName"].fillna("Unknown").astype(str)
            df["condition"] = df["condition"].fillna("Unknown").astype(str)
            df["review"] = df["review"].fillna("").astype(str)

        df["rating"] = df["rating"].astype(np.float32)
        df["usefulCount"] = df["usefulCount"].fillna(0).clip(lower=0).astype(np.float32)
        dt = pd.to_datetime(df["date"], format="%d-%b-%y", errors="coerce")
        df["datetime"] = dt.fillna(pd.Timestamp("2015-01-01"))
        df["year"] = df["datetime"].dt.year.astype(np.int16)
        df["month"] = df["datetime"].dt.month.astype(np.int8)
        df["positive_outcome"] = (df["rating"] >= POSITIVE_RATING_THRESHOLD).astype(np.int64)
        df["adverse_risk"] = (df["rating"] <= ADVERSE_RATING_THRESHOLD).astype(np.int64)

    return train_df, test_df


def split_train_val_chronological(
    train_df: pd.DataFrame,
    val_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically partition official train_df into train and validation subsets."""
    ordered = train_df.sort_values(["datetime", "uniqueID"], kind="mergesort").reset_index(drop=True)
    n_val = max(1, int(round(len(ordered) * val_fraction)))
    split_idx = len(ordered) - n_val
    return (
        ordered.iloc[:split_idx].reset_index(drop=True),
        ordered.iloc[split_idx:].reset_index(drop=True),
    )


def _build_structured_clinical_block(
    df: pd.DataFrame,
    global_mean: float,
    drug_stats: pd.DataFrame,
    cond_stats: pd.DataFrame,
    top_conditions: list[str],
    year_min: float,
    year_span: float,
    use_clinical_priors: bool = True,
    oof_sums_counts: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Construct the 16 structured pharmacological, engagement, and condition features.

    `oof_sums_counts` = (drug_sum, drug_cnt, cond_sum, cond_cnt) out-of-fold statistics used for
    training rows so that a review's own rating never enters its shrunk mean-rating prior.
    """
    if use_clinical_priors:
        d_sum = df["drugName"].map(drug_stats["sum"]).fillna(0.0).to_numpy(dtype=np.float32)
        d_cnt = df["drugName"].map(drug_stats["count"]).fillna(0.0).to_numpy(dtype=np.float32)
        c_sum = df["condition"].map(cond_stats["sum"]).fillna(0.0).to_numpy(dtype=np.float32)
        c_cnt = df["condition"].map(cond_stats["count"]).fillna(0.0).to_numpy(dtype=np.float32)
        if oof_sums_counts is not None:
            od_sum, od_cnt, oc_sum, oc_cnt = oof_sums_counts
            drug_prior = (od_sum + PRIOR_SHRINKAGE * global_mean) / (od_cnt + PRIOR_SHRINKAGE)
            cond_prior = (oc_sum + PRIOR_SHRINKAGE * global_mean) / (oc_cnt + PRIOR_SHRINKAGE)
        else:
            drug_prior = (d_sum + PRIOR_SHRINKAGE * global_mean) / (d_cnt + PRIOR_SHRINKAGE)
            cond_prior = (c_sum + PRIOR_SHRINKAGE * global_mean) / (c_cnt + PRIOR_SHRINKAGE)
        # Support counts carry no label information, so full training counts are used for all rows
        drug_sup_log = np.log1p(d_cnt)
        cond_sup_log = np.log1p(c_cnt)
    else:
        n = len(df)
        drug_prior = np.full(n, global_mean, dtype=np.float32)
        cond_prior = np.full(n, global_mean, dtype=np.float32)
        drug_sup_log = np.zeros(n, dtype=np.float32)
        cond_sup_log = np.zeros(n, dtype=np.float32)

    useful_log = np.log1p(df["usefulCount"].to_numpy(dtype=np.float32))
    rev_str = df["review"].astype(str)
    char_len_log = np.log1p(rev_str.str.len().to_numpy(dtype=np.float32))
    word_cnt_log = np.log1p(rev_str.str.split().str.len().fillna(0).to_numpy(dtype=np.float32))
    year_norm = (df["year"].to_numpy(dtype=np.float32) - year_min) / max(year_span, 1.0)

    num_block = np.column_stack(
        [
            drug_prior,
            cond_prior,
            drug_sup_log,
            cond_sup_log,
            useful_log,
            char_len_log,
            word_cnt_log,
            year_norm,
        ]
    ).astype(np.float32)
    num_names = [
        "drug_prior_shrunk",
        "condition_prior_shrunk",
        "drug_support_log",
        "condition_support_log",
        "useful_count_log",
        "review_char_len_log",
        "review_word_count_log",
        "year_normalized",
    ]

    cond_cols = []
    cond_names = []
    top_set = set(top_conditions)
    for cond in top_conditions:
        cond_cols.append((df["condition"] == cond).to_numpy(dtype=np.float32))
        cond_names.append(f"cond_{cond}")
    cond_cols.append((~df["condition"].isin(top_set)).to_numpy(dtype=np.float32))
    cond_names.append("cond_Other")

    cond_block = np.column_stack(cond_cols).astype(np.float32)
    return np.hstack([num_block, cond_block]), num_names + cond_names


def _oof_sum_count(
    keys: pd.Series,
    values: pd.Series,
    n_folds: int = 5,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row out-of-fold (sum, count) of `values` grouped by `keys` (K-fold target encoding)."""
    folds = np.random.default_rng(seed).integers(0, n_folds, size=len(keys))
    frame = pd.DataFrame({"k": keys.to_numpy(), "v": values.to_numpy(dtype=np.float64), "f": folds})
    total = frame.groupby("k")["v"].agg(["sum", "size"])
    sums = np.zeros(len(frame), dtype=np.float64)
    cnts = np.zeros(len(frame), dtype=np.float64)
    for f in range(n_folds):
        m = folds == f
        in_fold = frame[m].groupby("k")["v"].agg(["sum", "size"])
        k_m = frame.loc[m, "k"]
        sums[m] = total["sum"].reindex(k_m).to_numpy() - in_fold["sum"].reindex(k_m).to_numpy()
        cnts[m] = total["size"].reindex(k_m).to_numpy() - in_fold["size"].reindex(k_m).to_numpy()
    return sums.astype(np.float32), cnts.astype(np.float32)


def fit_gan_minmax(X_train: np.ndarray, clip_sigma: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit leak-free [-1, 1] min-max scaling bounds on clipped training features (W5 style)."""
    x_clipped = np.clip(X_train, -clip_sigma, clip_sigma)
    lo = x_clipped.min(axis=0)
    hi = x_clipped.max(axis=0)
    span = np.where((hi - lo) < 1e-6, 1.0, hi - lo)
    return lo.astype(np.float32), span.astype(np.float32)


def scale_to_gan(X: np.ndarray, lo: np.ndarray, span: np.ndarray, clip_sigma: float = 5.0) -> np.ndarray:
    """Map standardized clinical vectors into [-1, 1] for Tanh GAN generators."""
    x_clipped = np.clip(X, -clip_sigma, clip_sigma)
    scaled = 2.0 * (x_clipped - lo) / span - 1.0
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def unscale_from_gan(X_gan: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Invert [-1, 1] GAN output back into StandardScaler 64-D feature space."""
    return (0.5 * (X_gan + 1.0) * span + lo).astype(np.float32)


def prepare_medical_datasets(
    data_dir: Path | None = None,
    val_fraction: float = 0.15,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    tfidf_max_features: int = 25_000,
    n_svd_components: int = SVD_DIM,
    use_clinical_preprocessing: bool = True,
    seed: int = SEED,
    auto_download: bool = True,
) -> dict[str, Any]:
    """Build leak-free 64-D clinical datasets, dual labels, and ID mappings for Workshop 6.

    All text vectorizers, SVD projections, shrunk pharmacological priors, and feature scalers
    are fitted strictly on `train_df` (chronological 85% of official train split).
    """
    raw_train, test_df = load_raw_drug_reviews(
        data_dir=data_dir,
        max_train_rows=max_train_rows,
        max_test_rows=max_test_rows,
        clinical_cleaning=use_clinical_preprocessing,
        seed=seed,
        auto_download=auto_download,
    )
    train_df, val_df = split_train_val_chronological(raw_train, val_fraction=val_fraction)

    stop_words = CLINICAL_STOP_WORDS if use_clinical_preprocessing else "english"
    ngram_range = (1, 2) if use_clinical_preprocessing else (1, 1)

    vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features,
        ngram_range=ngram_range,
        min_df=3,
        sublinear_tf=True,
        stop_words=stop_words,
    )
    tfidf_tr = vectorizer.fit_transform(train_df["review"])
    tfidf_va = vectorizer.transform(val_df["review"])
    tfidf_te = vectorizer.transform(test_df["review"])

    eff_svd = min(n_svd_components, max(1, tfidf_tr.shape[1] - 1))
    svd = TruncatedSVD(n_components=eff_svd, random_state=seed)
    svd_tr = svd.fit_transform(tfidf_tr).astype(np.float32)
    svd_va = svd.transform(tfidf_va).astype(np.float32)
    svd_te = svd.transform(tfidf_te).astype(np.float32)

    if eff_svd < n_svd_components:
        pad = n_svd_components - eff_svd
        svd_tr = np.pad(svd_tr, ((0, 0), (0, pad)))
        svd_va = np.pad(svd_va, ((0, 0), (0, pad)))
        svd_te = np.pad(svd_te, ((0, 0), (0, pad)))

    svd_names = [f"review_svd_{i:02d}" for i in range(n_svd_components)]

    # Fit pharmacological and clinical condition priors strictly on train_df
    global_mean = float(train_df["rating"].mean())
    drug_stats = train_df.groupby("drugName")["rating"].agg(sum="sum", count="size")
    cond_stats = train_df.groupby("condition")["rating"].agg(sum="sum", count="size")
    top_conditions = (
        train_df.loc[train_df["condition"] != "Unknown", "condition"]
        .value_counts()
        .head(7)
        .index.tolist()
    )
    while len(top_conditions) < 7:
        top_conditions.append(f"Unused_{len(top_conditions)}")

    year_min = float(train_df["year"].min())
    year_span = float(train_df["year"].max() - year_min)

    oof_stats = None
    if use_clinical_preprocessing:
        d_sum_oof, d_cnt_oof = _oof_sum_count(train_df["drugName"], train_df["rating"], seed=seed)
        c_sum_oof, c_cnt_oof = _oof_sum_count(train_df["condition"], train_df["rating"], seed=seed)
        oof_stats = (d_sum_oof, d_cnt_oof, c_sum_oof, c_cnt_oof)

    struct_tr, struct_names = _build_structured_clinical_block(
        train_df,
        global_mean,
        drug_stats,
        cond_stats,
        top_conditions,
        year_min,
        year_span,
        use_clinical_priors=use_clinical_preprocessing,
        oof_sums_counts=oof_stats,
    )
    struct_va, _ = _build_structured_clinical_block(
        val_df,
        global_mean,
        drug_stats,
        cond_stats,
        top_conditions,
        year_min,
        year_span,
        use_clinical_priors=use_clinical_preprocessing,
    )
    struct_te, _ = _build_structured_clinical_block(
        test_df,
        global_mean,
        drug_stats,
        cond_stats,
        top_conditions,
        year_min,
        year_span,
        use_clinical_priors=use_clinical_preprocessing,
    )

    X_train_raw = np.hstack([svd_tr, struct_tr]).astype(np.float32)
    X_val_raw = np.hstack([svd_va, struct_va]).astype(np.float32)
    X_test_raw = np.hstack([svd_te, struct_te]).astype(np.float32)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    gan_lo, gan_span = fit_gan_minmax(X_train)

    # Contiguous IDs for HybridDrugNet (index 0 reserved for cold-start unseen drugs/conditions)
    unique_drugs = sorted(train_df["drugName"].unique())
    unique_conds = sorted(train_df["condition"].unique())
    drug2idx = {d: i + 1 for i, d in enumerate(unique_drugs)}
    cond2idx = {c: i + 1 for i, c in enumerate(unique_conds)}

    def _map_ids(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        d_idx = df["drugName"].map(drug2idx).fillna(0).to_numpy(dtype=np.int64)
        c_idx = df["condition"].map(cond2idx).fillna(0).to_numpy(dtype=np.int64)
        return d_idx, c_idx

    d_tr, c_tr = _map_ids(train_df)
    d_va, c_va = _map_ids(val_df)
    d_te, c_te = _map_ids(test_df)

    feature_names = svd_names + struct_names
    assert len(feature_names) == FEATURE_DIM, f"Expected {FEATURE_DIM} features, got {len(feature_names)}"

    # Drugs.com republishes the same patient review under brand and generic names; flag test
    # reviews whose exact text already appears in the fitted train/validation partitions.
    seen_texts = set(train_df["review"]) | set(val_df["review"])
    test_duplicate_mask = test_df["review"].isin(seen_texts).to_numpy(dtype=bool)

    return {
        "test_duplicate_mask": test_duplicate_mask,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "gan_lo": gan_lo,
        "gan_span": gan_span,
        "y_pos_train": train_df["positive_outcome"].to_numpy(dtype=np.int64),
        "y_pos_val": val_df["positive_outcome"].to_numpy(dtype=np.int64),
        "y_pos_test": test_df["positive_outcome"].to_numpy(dtype=np.int64),
        "y_adv_train": train_df["adverse_risk"].to_numpy(dtype=np.int64),
        "y_adv_val": val_df["adverse_risk"].to_numpy(dtype=np.int64),
        "y_adv_test": test_df["adverse_risk"].to_numpy(dtype=np.int64),
        # Default aliases for positive_outcome
        "y_train": train_df["positive_outcome"].to_numpy(dtype=np.int64),
        "y_val": val_df["positive_outcome"].to_numpy(dtype=np.int64),
        "y_test": test_df["positive_outcome"].to_numpy(dtype=np.int64),
        "drug_idx_train": d_tr,
        "cond_idx_train": c_tr,
        "drug_idx_val": d_va,
        "cond_idx_val": c_va,
        "drug_idx_test": d_te,
        "cond_idx_test": c_te,
        "n_drugs": len(drug2idx) + 1,
        "n_conditions": len(cond2idx) + 1,
        "drug2idx": drug2idx,
        "cond2idx": cond2idx,
        "feature_names": feature_names,
        "top_conditions": top_conditions,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "vectorizer": vectorizer,
        "svd": svd,
        "scaler": scaler,
        "svd_explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "train_end_date": str(train_df["datetime"].max().date()),
        "val_start_date": str(val_df["datetime"].min().date()),
        "val_end_date": str(val_df["datetime"].max().date()),
    }


def compute_pos_weight(y: np.ndarray) -> float:
    """Compute cost-sensitive positive class weight N_neg / N_pos for BCEWithLogitsLoss."""
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    if pos <= 0.0:
        return 1.0
    return neg / pos


def balance_and_augment_medical_data(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str = "oversample_jitter",
    continuous_cols: int = 56,
    noise_scale: float = 0.05,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Balance minority clinical class with medical-safe continuous-only Gaussian jitter.

    Indicator columns (`X[:, continuous_cols:]`) are never perturbed so mutually exclusive
    clinical condition memberships remain valid binary indicators.
    """
    if strategy == "none":
        return X, y

    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    if len(idx_pos) == 0 or len(idx_neg) == 0:
        return X, y

    maj_idx, min_idx = (idx_pos, idx_neg) if len(idx_pos) >= len(idx_neg) else (idx_neg, idx_pos)
    n_needed = len(maj_idx) - len(min_idx)
    if n_needed <= 0:
        return X, y

    sampled_min = rng.choice(min_idx, size=n_needed, replace=True)
    X_syn = X[sampled_min].copy()
    if strategy == "oversample_jitter":
        cont_std = X[min_idx, :continuous_cols].std(axis=0, keepdims=True)
        cont_std = np.where(cont_std < 1e-6, 1.0, cont_std)
        jitter = rng.normal(0.0, noise_scale, size=(n_needed, continuous_cols)).astype(np.float32)
        X_syn[:, :continuous_cols] += jitter * cont_std
    y_syn = y[sampled_min].copy()

    X_bal = np.vstack([X, X_syn]).astype(np.float32)
    y_bal = np.concatenate([y, y_syn]).astype(np.int64)
    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]
