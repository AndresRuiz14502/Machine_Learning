"""Workshop 6 — Automated Unit, Integration, and IEEE Compliance Test Suite.

Executes 20 deterministic tests across three quality layers:
  - 10 Unit Tests: clinical HTML/condition sanitization, negation preservation, chronological
    anti-leakage splitting, exact 64-D feature extraction, [-1, 1] GAN scaling roundtrip,
    clinical confusion/ECE/net-benefit metrics, monotonic operating thresholds, MovieLens W4
    (AE/VAE) and W2 (HybridNeuMF) tensor transfer counts, and Integrated Gradients completeness
    + SVD-to-token saliency backprojection.
  - 5 Integration Tests: W5 cGAN & WGAN-GP minority synthesis, trained Colab checkpoint loading
    and calibrated inference, JSON/CSV artifact schemas & split conservation (215,063 rows),
    subgroup/rare-disease fairness audit, and 15 qualitative cases + 5 clinical failure modes.
  - 5 Acceptance & Paper Compliance Tests: 5-6 page budget on `group7_medical_final_report.pdf`,
    single-paragraph 3-sentence abstract, >=25 BibTeX references cited exclusively in
    Introduction, zero bullet lists/code blocks + >=600-word clinical deployment assessment,
    and exact numerical traceability from JSON artifacts to `docs/w6/main.tex`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.interpretability import (
    backproject_review_token_saliency,
    compute_integrated_gradients,
    verify_ig_completeness,
)
from src.medical_metrics import (
    compute_clinical_metrics,
    compute_ece,
    select_clinical_operating_points,
)
from src.medical_preprocessing import (
    CLINICAL_STOP_WORDS,
    FEATURE_DIM,
    _clean_condition,
    _clean_text,
    _oof_sum_count,
    fit_gan_minmax,
    prepare_medical_datasets,
    scale_to_gan,
    split_train_val_chronological,
    unscale_from_gan,
)
from src.transfer import (
    ClinicalMLP,
    HybridDrugNet,
    TransferredAEClassifier,
    TransferredVAEClassifier,
    augment_minority_with_generator,
    train_medical_cgan,
    train_medical_minority_wgan_gp,
)


def _make_synthetic_drug_csvs(tmp_path: Path) -> Path:
    """Create a deterministic mini UCI Drug Review directory for fast leak-free unit tests."""
    rng = np.random.default_rng(42)
    drugs = ["Sertraline", "Mirtazapine", "Metformin", "Ibuprofen", "Clonazepam", "Prozac"]
    conds = [
        "Depression",
        "Anxiety",
        "Diabetes, Type 2",
        "Pain",
        "Insomnia",
        "24</span> users found this comment helpful.",
    ]
    pos_texts = [
        "This medicine saved my life &#039;no side effects&#039; and never failed me.",
        "Highly recommend after two weeks, very effective relief without nausea.",
        "Miracle medication, pain is gone and I sleep well every night.",
    ]
    neg_texts = [
        "Horrible severe anxiety and nausea, stopped taking after three days.",
        "Did not work at all, symptoms got worse and caused insomnia.",
        "No improvement whatsoever, severe headache and dizziness.",
    ]

    def _build_rows(n: int, start_id: int) -> pd.DataFrame:
        rows = []
        for i in range(n):
            is_pos = (i % 3) != 0
            rating = float(rng.choice([8.0, 9.0, 10.0]) if is_pos else rng.choice([1.0, 2.0, 3.0]))
            day = 1 + (i % 28)
            month = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"][i % 6]
            year = 14 + (i // 30) % 4
            rows.append(
                {
                    "uniqueID": start_id + i,
                    "drugName": drugs[i % len(drugs)],
                    "condition": conds[i % len(conds)],
                    "review": f'"{pos_texts[i % 3] if is_pos else neg_texts[i % 3]}"',
                    "rating": rating,
                    "date": f"{day:02d}-{month}-{year:02d}",
                    "usefulCount": int(i % 25),
                }
            )
        return pd.DataFrame(rows)

    train_df = _build_rows(120, 1000)
    test_df = _build_rows(45, 5000)
    # Inject unseen drug & condition in test to verify cold-start leak-free fallback
    test_df.loc[0, "drugName"] = "BrandNewExperimentalDrug"
    test_df.loc[0, "condition"] = "UltraRareSyndrome"

    train_df.to_csv(tmp_path / "drugsComTrain_raw.csv", index=False)
    test_df.to_csv(tmp_path / "drugsComTest_raw.csv", index=False)
    return tmp_path


# ===========================================================================
# 1. UNIT TESTS (Tests 01 - 10)
# ===========================================================================
def test_01_html_entity_decoding_and_negation_cleaning() -> None:
    raw = pd.Series(['"I&#039;ve had &quot;no&quot; relief   and   never slept."', None])
    cleaned = _clean_text(raw)
    assert cleaned.iloc[0] == "I've had \"no\" relief and never slept."
    assert cleaned.iloc[1] == ""
    for neg_word in ("no", "not", "never", "without", "cannot", "after", "before"):
        assert neg_word not in CLINICAL_STOP_WORDS


def test_02_corrupted_condition_sanitization() -> None:
    raw_conds = pd.Series(
        [
            "Depression",
            "17</span> users found this comment helpful.",
            "<span>broken html",
            "   ",
            None,
        ]
    )
    cleaned = _clean_condition(raw_conds)
    assert cleaned.tolist() == ["Depression", "Unknown", "Unknown", "Unknown", "Unknown"]


def test_03_chronological_split_ordering() -> None:
    df = pd.DataFrame(
        {
            "uniqueID": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            "datetime": pd.to_datetime(
                [
                    "2017-05-01",
                    "2014-01-10",
                    "2016-11-20",
                    "2015-03-15",
                    "2017-09-30",
                    "2013-08-04",
                    "2016-06-12",
                    "2017-11-11",
                    "2015-12-01",
                    "2016-01-25",
                ]
            ),
            "rating": [8, 2, 9, 7, 1, 10, 6, 3, 9, 8],
        }
    )
    tr, va = split_train_val_chronological(df, val_fraction=0.20)
    assert len(tr) == 8 and len(va) == 2
    assert tr["datetime"].max() <= va["datetime"].min()


def test_04_leak_free_feature_extraction_dim64(tmp_path: Path) -> None:
    data_dir = _make_synthetic_drug_csvs(tmp_path)
    bundle = prepare_medical_datasets(
        data_dir=data_dir,
        val_fraction=0.20,
        tfidf_max_features=300,
        n_svd_components=48,
        auto_download=False,
    )
    assert bundle["X_train"].shape[1] == FEATURE_DIM == 64
    assert bundle["X_val"].shape[1] == 64
    assert bundle["X_test"].shape[1] == 64
    assert len(bundle["feature_names"]) == 64
    assert np.isfinite(bundle["X_train"]).all()
    assert np.isfinite(bundle["X_test"]).all()
    # Unseen test drug/condition at index 0 maps cleanly to index 0 (cold-start bucket)
    assert int(bundle["drug_idx_test"][0]) == 0
    assert int(bundle["cond_idx_test"][0]) == 0
    # Synthetic reviews reuse 6 templates, so every test review is a cross-split duplicate
    assert bundle["test_duplicate_mask"].shape == (len(bundle["X_test"]),)
    assert bundle["test_duplicate_mask"].all()

    # Out-of-fold target encoding never lets a row see its own rating
    keys = pd.Series(["a", "a", "a", "b", "b"])
    vals = pd.Series([10.0, 1.0, 4.0, 7.0, 3.0])
    sums, cnts = _oof_sum_count(keys, vals, n_folds=3, seed=0)
    folds = np.random.default_rng(0).integers(0, 3, size=len(keys))
    for i in range(len(keys)):
        other = (keys == keys[i]).to_numpy() & (folds != folds[i])
        assert cnts[i] == other.sum() and np.isclose(sums[i], vals[other].sum())
        assert cnts[i] <= (keys == keys[i]).sum() - 1


def test_05_gan_range_roundtrip() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.2, size=(256, 64)).astype(np.float32)
    lo, span = fit_gan_minmax(X, clip_sigma=4.0)
    X_gan = scale_to_gan(X, lo, span, clip_sigma=4.0)
    assert float(X_gan.min()) >= -1.0 - 1e-6
    assert float(X_gan.max()) <= 1.0 + 1e-6
    X_rec = unscale_from_gan(X_gan, lo, span)
    np.testing.assert_allclose(X_rec, np.clip(X, -4.0, 4.0), atol=1e-5)


def test_06_clinical_metrics_perfect_and_degenerate() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.02, 0.05, 0.10, 0.90, 0.95, 0.98], dtype=np.float64)
    m = compute_clinical_metrics(y_true, y_prob, threshold=0.5)
    assert m["sensitivity"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["ppv"] == pytest.approx(1.0)
    assert m["npv"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["net_benefit"] > m["treat_all_net_benefit"]
    assert 0.0 <= compute_ece(y_true, y_prob) <= 0.15


def test_07_operating_thresholds_monotonicity() -> None:
    rng = np.random.default_rng(123)
    y_val = rng.integers(0, 2, size=600)
    p_val = np.clip(0.22 + 0.52 * y_val + rng.normal(0, 0.24, size=600), 0.01, 0.99)
    ops = select_clinical_operating_points(
        y_val,
        p_val,
        y_val,
        p_val,
        target_sensitivity=0.97,
        target_specificity=0.94,
    )
    t_screen = ops["high_sensitivity_screening"]["threshold"]
    t_youden = ops["youden_balanced"]["threshold"]
    t_confirm = ops["high_specificity_confirmation"]["threshold"]
    assert t_screen <= t_youden <= t_confirm
    assert ops["high_sensitivity_screening"]["sensitivity"] >= ops["high_specificity_confirmation"]["sensitivity"]


def test_08_w4_ae_and_vae_checkpoint_transfer() -> None:
    device = torch.device("cpu")
    ae_ckpt = PROJECT_ROOT / "checkpoints" / "ae_best.pt"
    vae_ckpt = PROJECT_ROOT / "checkpoints" / "vae_best.pt"
    assert ae_ckpt.is_file() and vae_ckpt.is_file()

    ae_clf = TransferredAEClassifier(input_dim=64, z_dim=16, freeze_encoder=True)
    vae_clf = TransferredVAEClassifier(input_dim=64, z_dim=16, beta=4.0, freeze_encoder=True)
    assert ae_clf.load_pretrained_encoder(ae_ckpt, device) == 32
    assert vae_clf.load_pretrained_encoder(vae_ckpt, device) == 34


def test_09_w2_hybrid_drug_net_checkpoint_transfer() -> None:
    device = torch.device("cpu")
    w2_ckpt = PROJECT_ROOT / "checkpoints" / "model_best.pt"
    assert w2_ckpt.is_file()
    hybrid = HybridDrugNet(n_drugs=100, n_conditions=40, feature_dim=64)
    matched = hybrid.load_w2_neumf_backbone(w2_ckpt, device)
    assert matched == 23
    x = torch.randn(8, 64)
    d = torch.randint(0, 100, (8,))
    c = torch.randint(0, 40, (8,))
    logits = hybrid(x, d, c)
    assert logits.shape == (8,) and torch.isfinite(logits).all()


def test_10_integrated_gradients_completeness_and_token_backprojection() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = ClinicalMLP(in_dim=64, hidden_dims=(32, 16), dropout=0.1).eval()

    texts = [
        "saved my life no side effects highly recommend",
        "horrible severe anxiety nausea stopped taking immediately",
        "worked well for pain and helped sleep without headache",
        "did not work symptoms worse severe dizziness",
    ] * 8
    vec = TfidfVectorizer(max_features=64, ngram_range=(1, 2), stop_words=CLINICAL_STOP_WORDS)
    X_tfidf = vec.fit_transform(texts)
    n_comp = min(12, X_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    Z_svd = svd.fit_transform(X_tfidf).astype(np.float32)
    pad = np.random.default_rng(42).normal(0, 1, size=(len(texts), 64 - n_comp)).astype(np.float32)
    X_raw = np.hstack([Z_svd, pad])
    scaler = StandardScaler().fit(X_raw)
    X_std = scaler.transform(X_raw).astype(np.float32)

    ig = compute_integrated_gradients(model, X_std[:8], device=device, steps=50)
    mae = verify_ig_completeness(model, X_std[:8], ig, device=device)
    assert ig.shape == (8, 64)
    assert mae < 1e-2

    toks = backproject_review_token_saliency(
        model, X_std[0], texts[0], vec, svd, scaler, device=device, top_k=4
    )
    assert len(toks) > 0 and all("token" in t and "saliency" in t for t in toks)


# ===========================================================================
# 2. INTEGRATION TESTS (Tests 11 - 15)
# ===========================================================================
def test_11_w5_cgan_and_wgan_gp_minority_synthesis() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(160, 64)).astype(np.float32)
    X[:, 56:64] = 0.0
    X[:, 56] = 1.0
    y = np.array([1] * 32 + [0] * 128, dtype=np.int64)
    lo, span = fit_gan_minmax(X)
    device = torch.device("cpu")

    cgan_g, c_hist = train_medical_cgan(X, y, lo, span, device=device, epochs=2, batch_size=64)
    X_aug_c, y_aug_c = augment_minority_with_generator(
        X, y, cgan_g, lo, span, device=device, conditional=True, target_ratio=1.0
    )
    assert len(c_hist) == 2
    assert int((y_aug_c == 1).sum()) == int((y_aug_c == 0).sum()) == 128
    assert np.isfinite(X_aug_c).all()

    wgan_g, w_hist = train_medical_minority_wgan_gp(
        X[y == 1], lo, span, device=device, epochs=2, batch_size=16, n_critic=2
    )
    X_aug_w, y_aug_w = augment_minority_with_generator(
        X, y, wgan_g, lo, span, device=device, conditional=False, target_ratio=0.5
    )
    assert len(w_hist) == 2
    assert int((y_aug_w == 1).sum()) == 64


def test_12_trained_medical_checkpoints_exist_and_infer() -> None:
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    expected = [
        "medical_mlp_best.pt",
        "medical_ae_transferred.pt",
        "medical_hybrid_best.pt",
        "medical_cgan_best.pt",
        "medical_adverse_mlp_best.pt",
    ]
    for name in expected:
        assert (ckpt_dir / name).is_file(), f"Missing trained checkpoint {name}"

    device = torch.device("cpu")
    mlp_payload = torch.load(ckpt_dir / "medical_mlp_best.pt", map_location=device, weights_only=False)
    mlp = ClinicalMLP(in_dim=64)
    mlp.load_state_dict(mlp_payload["model_state_dict"] if "model_state_dict" in mlp_payload else mlp_payload)
    mlp.eval()
    with torch.no_grad():
        probs = torch.sigmoid(mlp(torch.zeros(4, 64))).numpy()
    assert probs.shape == (4,) and np.all((probs > 0.0) & (probs < 1.0))


def test_13_metrics_summary_and_csv_artifacts_schema() -> None:
    runs_dir = PROJECT_ROOT / "runs" / "workshop6"
    summary_path = runs_dir / "medical_metrics_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    sc = summary["split_counts"]
    assert sc["train_samples"] + sc["val_samples"] == sc["raw_official_train"] == 161297
    assert sc["raw_official_train"] + sc["test_samples"] == sc["total_samples"] == 215063
    assert summary["transfer_diagnostics"]["w4_ae_matched_tensors"] == 32
    assert summary["transfer_diagnostics"]["w4_vae_matched_tensors"] == 34
    assert summary["transfer_diagnostics"]["w2_neumf_matched_tensors"] == 23

    # Every reported test metric must be recomputable from the saved probability artifact
    npz = np.load(runs_dir / "test_probabilities.npz")
    y_pos = npz["y_pos_test"].astype(np.int64)
    assert len(y_pos) == sc["test_samples"]
    dup = npz["test_duplicate_mask"].astype(bool)
    assert int(dup.sum()) == summary["duplicate_audit"]["test_rows_duplicated_in_train_val"]
    for name, ref in summary["positive_outcome_models"].items():
        m = compute_clinical_metrics(y_pos, npz[f"pos__{name}"])
        assert abs(m["roc_auc"] - ref["roc_auc"]) < 1e-3, name
        m_dedup = compute_clinical_metrics(y_pos[~dup], npz[f"pos__{name}"][~dup])
        assert abs(m_dedup["roc_auc"] - summary["positive_outcome_models_dedup"][name]["roc_auc"]) < 1e-3, name

    for csv_name in (
        "master_w1_w6_comparison.csv",
        "ablation_positive_outcome.csv",
        "ablation_adverse_risk.csv",
        "subgroup_fairness.csv",
        "threshold_analysis.csv",
    ):
        df = pd.read_csv(runs_dir / csv_name)
        assert len(df) >= 3, f"{csv_name} is unexpectedly empty"


def test_14_subgroup_fairness_and_operating_points_audit() -> None:
    runs_dir = PROJECT_ROOT / "runs" / "workshop6"
    fair_df = pd.read_csv(runs_dir / "subgroup_fairness.csv")
    subgroups = set(fair_df["subgroup"].tolist())
    assert "Rare Conditions (<50 reviews)" in subgroups
    assert "Birth Control" in subgroups
    assert "Depression" in subgroups
    assert (fair_df["roc_auc"] > 0.80).all()

    summary = json.loads((runs_dir / "medical_metrics_summary.json").read_text(encoding="utf-8"))
    ops = summary["positive_operating_points"]
    # Thresholds are tuned on validation (target 0.90); held-out test must stay close to target
    assert ops["high_sensitivity_screening"]["sensitivity"] >= 0.88
    assert ops["high_specificity_confirmation"]["specificity"] >= 0.75


def test_15_interpretability_and_five_failure_modes_completeness() -> None:
    interp_path = PROJECT_ROOT / "runs" / "workshop6" / "interpretability_cases.json"
    assert interp_path.is_file()
    interp = json.loads(interp_path.read_text(encoding="utf-8"))
    assert len(interp["qualitative_cases"]) == 15
    assert len(interp["structured_failure_modes"]) == 5
    assert interp["ig_completeness_mae"] < 1e-3

    failure_ids = {int(fc["test_row_index"]) for fc in interp["structured_failure_modes"]}
    assert len(failure_ids) == 5, "Each failure mode must document a distinct test review"
    assert interp["explained_model"] == json.loads(
        (PROJECT_ROOT / "runs" / "workshop6" / "medical_metrics_summary.json").read_text(encoding="utf-8")
    )["best_model"], "Integrated Gradients must explain the deployed champion"
    for fc in interp["structured_failure_modes"]:
        assert fc.get("failure_category")
        assert fc.get("patient_harm_assessment")
        assert fc.get("clinician_detection_mechanism")


# ===========================================================================
# 3. ACCEPTANCE & IEEE PAPER COMPLIANCE TESTS (Tests 16 - 20)
# ===========================================================================
def test_16_final_pdf_exists_and_page_budget_5_to_6_pages() -> None:
    pdf_path = PROJECT_ROOT / "group7_medical_final_report.pdf"
    if not pdf_path.is_file():
        pytest.skip("Final PDF is submitted through the course platform and is not versioned in git")
    assert pdf_path.stat().st_size > 200_000
    pdf_bytes = pdf_path.read_bytes()
    chunks = [pdf_bytes]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.DOTALL):
        try:
            chunks.append(zlib.decompress(m.group(1)))
        except Exception:
            pass
    pages = re.findall(rb"/Type\s*/Page\b(?!s)", b" ".join(chunks))
    assert 5 <= len(pages) <= 6, f"Expected 5-6 pages in IEEE report, found {len(pages)}"


def test_17_abstract_three_sentences_single_paragraph() -> None:
    tex = (PROJECT_ROOT / "docs" / "w6" / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.DOTALL)
    assert m is not None
    abstract_body = m.group(1).strip()
    assert "\n\n" not in abstract_body, "Abstract must be a single paragraph"
    sentences = [s.strip() for s in re.split(r"\.\s+|\.$", abstract_body) if s.strip()]
    assert len(sentences) == 3, f"Abstract must have exactly 3 sentences, found {len(sentences)}"


def test_18_all_26_references_cited_exclusively_in_introduction() -> None:
    bib = (PROJECT_ROOT / "docs" / "w6" / "bibliography.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib))
    assert len(bib_keys) >= 25

    tex = (PROJECT_ROOT / "docs" / "w6" / "main.tex").read_text(encoding="utf-8")
    intro_match = re.search(
        r"\\section\{Introduction\}(.*?)\\section\{Methods and Materials\}",
        tex,
        flags=re.DOTALL,
    )
    assert intro_match is not None
    intro_text = intro_match.group(1)
    non_intro_text = tex[: intro_match.start(1)] + tex[intro_match.end(1) :]

    intro_cited: set[str] = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", intro_text):
        intro_cited.update(k.strip() for k in grp.split(",") if k.strip())

    outside_cites = re.findall(r"\\cite\{([^}]+)\}", non_intro_text)
    assert outside_cites == [], f"Citations found outside Introduction: {outside_cites}"
    assert intro_cited == bib_keys, f"Uncited or missing keys: {bib_keys ^ intro_cited}"


def test_19_no_bullet_lists_or_code_blocks_and_600_word_clinical_assessment() -> None:
    tex = (PROJECT_ROOT / "docs" / "w6" / "main.tex").read_text(encoding="utf-8")
    for forbidden in (r"\begin{itemize}", r"\begin{enumerate}", r"\begin{lstlisting}", r"\begin{verbatim}"):
        assert forbidden not in tex, f"Forbidden environment {forbidden} found in IEEE paper"

    clin_match = re.search(
        r"\\subsection\{Clinical Relevance, Interpretability, and Regulatory Deployment Assessment\}(.*?)\\section\{Conclusions\}",
        tex,
        flags=re.DOTALL,
    )
    assert clin_match is not None
    plain_words = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", clin_match.group(1))
    plain_words = re.sub(r"[{}$\\#%~_]", " ", plain_words)
    word_count = len(plain_words.split())
    assert word_count >= 600, f"Clinical assessment must be >=600 words, found {word_count}"


def test_20_all_paper_metrics_traceable_to_json_artifacts() -> None:
    tex = (PROJECT_ROOT / "docs" / "w6" / "main.tex").read_text(encoding="utf-8")
    summary = json.loads(
        (PROJECT_ROOT / "runs" / "workshop6" / "medical_metrics_summary.json").read_text(encoding="utf-8")
    )
    pos = summary["positive_outcome_models"]
    adv = summary["adverse_risk_models"]
    ops = summary["positive_operating_points"]

    traceable_values = [
        f"{pos['W5_ClinicalMLP_CostSensitive']['roc_auc']:.4f}",
        f"{pos['W5_ClinicalMLP_Unweighted']['roc_auc']:.4f}",
        f"{pos['W4_MovieLens_AE_Frozen']['roc_auc']:.4f}",
        f"{pos['W4_MovieLens_AE_FineTuned']['roc_auc']:.4f}",
        f"{pos['W2_HybridDrugNet_Transferred']['roc_auc']:.4f}",
        f"{pos['W5_ClinicalMLP_cGAN']['ece']:.4f}",
        f"{ops['high_sensitivity_screening']['sensitivity']:.4f}",
        f"{adv['AdvRisk_MLP_CostSensitive']['sensitivity']:.4f}",
        f"{adv['AdvRisk_MLP_W5_cGAN']['ece']:.4f}",
        f"{summary['subgroup_fairness_summary']['sensitivity_gap']:.4f}",
        f"{summary['positive_outcome_models_dedup'][summary['best_model']]['roc_auc']:.4f}",
        f"{summary['seed_robustness']['W4_RandomInit_AE_FineTuned']['dedup_auc_mean']:.4f}",
        f"{summary['seed_robustness']['W4_MovieLens_AE_FineTuned']['dedup_auc_mean']:.4f}",
        f"{summary['gan_diagnostics']['cgan_adverse_real_vs_synthetic_auc']:.4f}",
        f"{summary['duplicate_audit']['test_rows_duplicated_in_train_val']:,}",
    ]
    for val in traceable_values:
        assert val in tex, f"Metric {val} from JSON summary missing in main.tex"
