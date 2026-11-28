"""Workshop 6 — Medical Data Handling and Preprocessing for UCI ML Drug Review Dataset.

Adapts the repository's leak-free splitting and 64-D feature pipeline to clinical
patient drug reviews (drugsComTrain_raw.csv / drugsComTest_raw.csv):
  - HTML entity unescaping and corrupted condition filtering
  - Chronological / stratified train-validation split (test remains official held-out)
  - Leak-free 64-D clinical feature matrix (48 TF-IDF SVD + 8 drug/condition/temporal
    statistics + 8 top-condition indicators), fitted strictly on train
  - Class imbalance utilities (class weights, oversampling, and medical Gaussian jitter)
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURE_DIM = 64
POSITIVE_RATING_THRESHOLD = 7.0
ADVERSE_RATING_THRESHOLD = 3.0

_CORRUPTED_COND_RE = re.compile(r"users found this comment helpful", re.IGNORECASE)


def resolve_drug_data_dir(candidate_paths: list[Path] | None = None) -> Path:
    """Locate the directory containing drugsComTrain_raw.csv and drugsComTest_raw.csv."""
    if candidate_paths is None:
        candidate_paths = [
            PROJECT_ROOT / "dataSet",
            PROJECT_ROOT.parent / "dataSet",
            Path("dataSet"),
        ]
    for p in candidate_paths:
        if (p / "drugsComTrain_raw.csv").exists() and (p / "drugsComTest_raw.csv").exists():
            return p
    raise FileNotFoundError(
        "Could not find 'drugsComTrain_raw.csv' and 'drugsComTest_raw.csv' in dataSet/."
    )


def _clean_text(series: pd.Series) -> pd.Series:
    """Unescape HTML entities, strip surrounding quotes, and normalize whitespace."""
    return (
        series.fillna("")
        .astype(str)
        .map(html.unescape)
        .str.strip()
        .str.strip('"')
        .str.replace(r"\s+", " ", regex=True)
    )


def _clean_condition(series: pd.Series) -> pd.Series:
    """Clean missing or corrupted condition labels (e.g. '</span> users found...')."""
    cleaned = _clean_text(series)
    is_bad = (cleaned == "") | cleaned.str.contains(_CORRUPTED_COND_RE, na=True)
    return cleaned.where(~is_bad, "Unknown")


def load_raw_drug_reviews(
    data_dir: Path | None = None,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean UCI ML Drug Review train and test CSV files."""
    if data_dir is None:
        data_dir = resolve_drug_data_dir()

    train_df = pd.read_csv(data_dir / "drugsComTrain_raw.csv")
    test_df = pd.read_csv(data_dir / "drugsComTest_raw.csv")

    if max_train_rows is not None and max_train_rows < len(train_df):
        train_df = train_df.sample(n=max_train_rows, random_state=seed).reset_index(drop=True)
    if max_test_rows is not None and max_test_rows < len(test_df):
        test_df = test_df.sample(n=max_test_rows, random_state=seed).reset_index(drop=True)

    for df in (train_df, test_df):
        df["drugName"] = _clean_text(df["drugName"])
        df["condition"] = _clean_condition(df["condition"])
        df["review"] = _clean_text(df["review"])
        df["rating"] = df["rating"].astype(np.float32)
        df["usefulCount"] = df["usefulCount"].fillna(0).clip(lower=0).astype(np.float32)
        dt = pd.to_datetime(df["date"], format="%d-%b-%y", errors="coerce")
        df["datetime"] = dt
        df["year"] = dt.dt.year.fillna(2015).astype(np.int16)
        df["month"] = dt.dt.month.fillna(1).astype(np.int8)
        df["positive_outcome"] = (df["rating"] >= POSITIVE_RATING_THRESHOLD).astype(np.int64)
        df["adverse_risk"] = (df["rating"] <= ADVERSE_RATING_THRESHOLD).astype(np.int64)

    return train_df, test_df


def split_train_val_chronological(
    train_df: pd.DataFrame,
    val_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split official train_df chronologically into train and validation sets (no leakage)."""
    ordered = train_df.sort_values(["datetime", "uniqueID"], kind="mergesort").reset_index(drop=True)
    n_val = max(1, int(len(ordered) * val_fraction))
    split_idx = len(ordered) - n_val
    return ordered.iloc[:split_idx].reset_index(drop=True), ordered.iloc[split_idx:].reset_index(drop=True)


def _build_structured_stats(
    df: pd.DataFrame,
    global_mean: float,
    drug_stats: pd.DataFrame,
    cond_stats: pd.DataFrame,
    top_conditions: list[str],
    year_min: float,
    year_span: float,
) -> tuple[np.ndarray, list[str]]:
    """Compute 8 structured clinical features + 8 condition indicators (16 dims total)."""
    d_mean = df["drugName"].map(drug_stats["mean"]).fillna(global_mean).to_numpy(dtype=np.float32)
    d_cnt = np.log1p(df["drugName"].map(drug_stats["count"]).fillna(0.0).to_numpy(dtype=np.float32))
    c_mean = df["condition"].map(cond_stats["mean"]).fillna(global_mean).to_numpy(dtype=np.float32)
    c_cnt = np.log1p(df["condition"].map(cond_stats["count"]).fillna(0.0).to_numpy(dtype=np.float32))
    useful_log = np.log1p(df["usefulCount"].to_numpy(dtype=np.float32))
    char_len_log = np.log1p(df["review"].str.len().to_numpy(dtype=np.float32))
    word_cnt_log = np.log1p(df["review"].str.split().str.len().to_numpy(dtype=np.float32))
    year_norm = ((df["year"].to_numpy(dtype=np.float32) - year_min) / max(year_span, 1.0))

    num_block = np.column_stack(
        [d_mean, d_cnt, c_mean, c_cnt, useful_log, char_len_log, word_cnt_log, year_norm]
    ).astype(np.float32)
    num_names = [
        "drug_mean_rating",
        "drug_support_log",
        "condition_mean_rating",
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


def prepare_medical_datasets(
    data_dir: Path | None = None,
    target_col: str = "positive_outcome",
    val_fraction: float = 0.15,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    tfidf_max_features: int = 10_000,
    n_svd_components: int = 48,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build leak-free 64-D clinical datasets and ID mappings for Workshop 6.

    All text vectorizers, SVD projections, drug/condition priors, and feature scalers
    are fitted strictly on the training split.
    """
    if target_col not in ("positive_outcome", "adverse_risk"):
        raise ValueError(f"Unsupported target_col={target_col!r}")

    raw_train, test_df = load_raw_drug_reviews(
        data_dir=data_dir,
        max_train_rows=max_train_rows,
        max_test_rows=max_test_rows,
        seed=seed,
    )
    train_df, val_df = split_train_val_chronological(raw_train, val_fraction=val_fraction)

    # Fit TF-IDF + SVD strictly on train_df
    vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        stop_words="english",
    )
    tfidf_tr = vectorizer.fit_transform(train_df["review"])
    tfidf_va = vectorizer.transform(val_df["review"])
    tfidf_te = vectorizer.transform(test_df["review"])

    svd_dim = min(n_svd_components, max(1, tfidf_tr.shape[1] - 1))
    svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
    svd_tr = svd.fit_transform(tfidf_tr).astype(np.float32)
    svd_va = svd.transform(tfidf_va).astype(np.float32)
    svd_te = svd.transform(tfidf_te).astype(np.float32)

    if svd_dim < n_svd_components:
        pad = n_svd_components - svd_dim
        svd_tr = np.pad(svd_tr, ((0, 0), (0, pad)))
        svd_va = np.pad(svd_va, ((0, 0), (0, pad)))
        svd_te = np.pad(svd_te, ((0, 0), (0, pad)))

    svd_names = [f"review_svd_{i}" for i in range(n_svd_components)]

    # Fit structured clinical priors strictly on train_df
    global_mean = float(train_df["rating"].mean())
    drug_stats = train_df.groupby("drugName")["rating"].agg(mean="mean", count="size")
    cond_stats = train_df.groupby("condition")["rating"].agg(mean="mean", count="size")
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

    struct_tr, struct_names = _build_structured_stats(
        train_df, global_mean, drug_stats, cond_stats, top_conditions, year_min, year_span
    )
    struct_va, _ = _build_structured_stats(
        val_df, global_mean, drug_stats, cond_stats, top_conditions, year_min, year_span
    )
    struct_te, _ = _build_structured_stats(
        test_df, global_mean, drug_stats, cond_stats, top_conditions, year_min, year_span
    )

    X_train_raw = np.hstack([svd_tr, struct_tr]).astype(np.float32)
    X_val_raw = np.hstack([svd_va, struct_va]).astype(np.float32)
    X_test_raw = np.hstack([svd_te, struct_te]).astype(np.float32)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    # Contiguous IDs for HybridDrugNet (index 0 reserved for unseen drugs/conditions)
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
    assert len(feature_names) == FEATURE_DIM

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": train_df[target_col].to_numpy(dtype=np.int64),
        "y_val": val_df[target_col].to_numpy(dtype=np.int64),
        "y_test": test_df[target_col].to_numpy(dtype=np.int64),
        "drug_idx_train": d_tr,
        "cond_idx_train": c_tr,
        "drug_idx_val": d_va,
        "cond_idx_val": c_va,
        "drug_idx_test": d_te,
        "cond_idx_test": c_te,
        "n_drugs": len(drug2idx) + 1,
        "n_conditions": len(cond2idx) + 1,
        "feature_names": feature_names,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "vectorizer": vectorizer,
        "svd": svd,
        "scaler": scaler,
        "target_col": target_col,
    }


def compute_pos_weight(y: np.ndarray) -> float:
    """Compute positive-class weight (neg / pos) for cost-sensitive BCEWithLogitsLoss."""
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    if pos == 0:
        return 1.0
    return neg / pos


def balance_and_augment_medical_data(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str = "oversample_jitter",
    noise_scale: float = 0.05,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Handle class imbalance via minority oversampling and medical-safe Gaussian jitter."""
    if strategy == "none":
        return X, y

    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    if len(idx_pos) == 0 or len(idx_neg) == 0:
        return X, y

    if len(idx_pos) > len(idx_neg):
        maj_idx, min_idx = idx_pos, idx_neg
    else:
        maj_idx, min_idx = idx_neg, idx_pos

    n_needed = len(maj_idx) - len(min_idx)
    if n_needed <= 0:
        return X, y

    sampled_min = rng.choice(min_idx, size=n_needed, replace=True)
    X_syn = X[sampled_min].copy()
    if strategy == "oversample_jitter":
        col_std = X[min_idx].std(axis=0, keepdims=True)
        col_std[col_std < 1e-6] = 1e-6
        X_syn = X_syn + rng.normal(0.0, noise_scale, size=X_syn.shape).astype(np.float32) * col_std
    y_syn = y[sampled_min].copy()

    X_bal = np.vstack([X, X_syn]).astype(np.float32)
    y_bal = np.concatenate([y, y_syn]).astype(np.int64)
    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]
