"""Workshop 6 — Domain Transfer Architectures & Generative Balancing (W1-W5 -> Medical).

Connects all prior course workshops directly to the UCI ML Drug Review clinical domain:
  - W1 Baselines Retrained: `DrugConditionBiasBaseline` (mu + b_drug + b_cond),
    `LogisticRegression`, and `HistGradientBoostingClassifier`
  - W2 Architecture Modification + Backbone Transfer (`HybridDrugNet`):
    Adapts `HybridNeuMF` (src/model.py) from (user, movie, genres) to
    (drug, condition, 64-D clinical features) with exact 181->128->64->32 `mlp_tower`
    and 96->1 `fusion_head` tensor transfer from `checkpoints/model_best.pt`
  - W4 Autoencoder & Variational Autoencoder Transfer (`TransferredAEClassifier`,
    `TransferredVAEClassifier`): Loads `checkpoints/ae_best.pt` and `checkpoints/vae_best.pt`
    from `src/autoencoder.py` under frozen feature-reuse and two-phase fine-tuning
  - W5 Generative Imbalance Mitigation (`train_medical_cgan`, `train_medical_wgan_gp`):
    Reuses `ConditionalGenerator`, `ConditionalDiscriminator`, `Generator`, and `Critic`
    from `src/gan.py` to synthesize minority clinical profiles (e.g., `adverse_risk == 1`)
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.autoencoder import StandardAutoencoder, VariationalAutoencoder
from src.gan import (
     DATA_DIM,
    NOISE_DIM,
    ConditionalDiscriminator,
    ConditionalGenerator,
    Critic,
    Generator,
)
from src.medical_preprocessing import (
    FEATURE_DIM,
    SEED,
    compute_pos_weight,
    scale_to_gan,
    unscale_from_gan,
)


def set_transfer_seeds(seed: int = SEED) -> None:
    """Fix NumPy and PyTorch RNG seeds for deterministic transfer experiments."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Workshop 1 Classical Baselines Adapted to Clinical Data
# ---------------------------------------------------------------------------
class DrugConditionBiasBaseline:
    """Pharmacological analog of W1 Collaborative Bias (logit = mu + b_drug + b_cond)."""

    def __init__(self, reg: float = 10.0) -> None:
        self.reg = float(reg)
        self.global_logit: float = 0.0
        self.drug_bias: np.ndarray = np.zeros(1, dtype=np.float32)
        self.cond_bias: np.ndarray = np.zeros(1, dtype=np.float32)

    def fit(
        self,
        drug_idx: np.ndarray,
        cond_idx: np.ndarray,
        y: np.ndarray,
        n_drugs: int,
        n_conditions: int,
        n_iter: int = 8,
    ) -> "DrugConditionBiasBaseline":
        y_f = y.astype(np.float64)
        p0 = np.clip(y_f.mean(), 1e-4, 1.0 - 1e-4)
        self.global_logit = float(np.log(p0 / (1.0 - p0)))
        # Work in centered probability residual space then map via calibrated logit
        mu = float(p0)
        b_d = np.zeros(n_drugs, dtype=np.float64)
        b_c = np.zeros(n_conditions, dtype=np.float64)
        d_counts = np.bincount(drug_idx, minlength=n_drugs).astype(np.float64)
        c_counts = np.bincount(cond_idx, minlength=n_conditions).astype(np.float64)

        for _ in range(n_iter):
            res_d = y_f - mu - b_c[cond_idx]
            b_d = np.bincount(drug_idx, weights=res_d, minlength=n_drugs) / (d_counts + self.reg)
            b_d[0] = 0.0
            res_c = y_f - mu - b_d[drug_idx]
            b_c = np.bincount(cond_idx, weights=res_c, minlength=n_conditions) / (c_counts + self.reg)
            b_c[0] = 0.0

        self._mu_prob = mu
        self.drug_bias = b_d.astype(np.float32)
        self.cond_bias = b_c.astype(np.float32)
        return self

    def predict_proba(self, drug_idx: np.ndarray, cond_idx: np.ndarray) -> np.ndarray:
        d_safe = np.clip(drug_idx, 0, len(self.drug_bias) - 1)
        c_safe = np.clip(cond_idx, 0, len(self.cond_bias) - 1)
        pred = self._mu_prob + self.drug_bias[d_safe] + self.cond_bias[c_safe]
        return np.clip(pred, 0.01, 0.99).astype(np.float64)


def train_w1_medical_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    drug_train: np.ndarray,
    cond_train: np.ndarray,
    drug_val: np.ndarray,
    cond_val: np.ndarray,
    drug_test: np.ndarray,
    cond_test: np.ndarray,
    n_drugs: int,
    n_conditions: int,
    seed: int = SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Train W1-equivalent Bias, Logistic Regression, and Gradient Boosting baselines."""
    bias_model = DrugConditionBiasBaseline(reg=12.0).fit(
        drug_train, cond_train, y_train, n_drugs=n_drugs, n_conditions=n_conditions
    )
    lr_clf = LogisticRegression(C=1.0, max_iter=400, class_weight="balanced", random_state=seed)
    lr_clf.fit(X_train, y_train)

    pos_w = compute_pos_weight(y_train)
    sample_w = np.where(y_train == 1, pos_w, 1.0)
    gb_clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, max_depth=6, random_state=seed
    )
    gb_clf.fit(X_train, y_train, sample_weight=sample_w)

    return {
        "W1_DrugCondBias": {
            "val": bias_model.predict_proba(drug_val, cond_val),
            "test": bias_model.predict_proba(drug_test, cond_test),
        },
        "W1_LogisticRegression": {
            "val": lr_clf.predict_proba(X_val)[:, 1],
            "test": lr_clf.predict_proba(X_test)[:, 1],
        },
        "W1_HistGradientBoosting": {
            "val": gb_clf.predict_proba(X_val)[:, 1],
            "test": gb_clf.predict_proba(X_test)[:, 1],
        },
    }


# ---------------------------------------------------------------------------
# 2. Deep Clinical & Domain-Transferred PyTorch Architectures (W2, W4, W5)
# ---------------------------------------------------------------------------
class ClinicalMLP(nn.Module):
    """Tabular MLP classifier over 64-D clinical profiles (W5 downstream classifier analog)."""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = int(in_dim)
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TransferredAEClassifier(nn.Module):
    """W4 StandardAutoencoder encoder transferred to clinical classification."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        z_dim: int = 16,
        freeze_encoder: bool = True,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.autoencoder = StandardAutoencoder(
            input_dim=input_dim, hidden_dims=(128, 64), z_dim=z_dim, dropout_rate=0.10
        )
        self.head = nn.Sequential(
            nn.Linear(z_dim, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.set_frozen(freeze_encoder)

    def set_frozen(self, freeze: bool) -> None:
        self.freeze_encoder = bool(freeze)
        for p in self.autoencoder.parameters():
            p.requires_grad = not self.freeze_encoder

    def load_pretrained_encoder(self, ckpt_path: Path, device: torch.device, state_key: str = "model_state_dict") -> int:
        """Load W4 StandardAutoencoder weights (`model_state_dict` or `dae_state_dict`)."""
        if not ckpt_path.exists():
            return 0
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = payload.get(state_key) or payload.get("model_state") or payload
        own = self.autoencoder.state_dict()
        matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        if matched:
            own.update(matched)
            self.autoencoder.load_state_dict(own)
        return len(matched)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            self.autoencoder.eval()
            with torch.no_grad():
                z = self.autoencoder.encode(x)
        else:
            z = self.autoencoder.encode(x)
        return self.head(z).squeeze(-1)


class TransferredVAEClassifier(nn.Module):
    """W4 beta-VAE encoder (`mu(x)`) transferred to clinical outcome prediction."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        z_dim: int = 16,
        beta: float = 4.0,
        freeze_encoder: bool = True,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.vae = VariationalAutoencoder(
            input_dim=input_dim, hidden_dims=(128, 64), z_dim=z_dim, beta=beta, dropout_rate=0.10
        )
        self.head = nn.Sequential(
            nn.Linear(z_dim, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.set_frozen(freeze_encoder)

    def set_frozen(self, freeze: bool) -> None:
        self.freeze_encoder = bool(freeze)
        for p in self.vae.parameters():
            p.requires_grad = not self.freeze_encoder

    def load_pretrained_encoder(self, ckpt_path: Path, device: torch.device) -> int:
        """Load W4 VariationalAutoencoder weights from `checkpoints/vae_best.pt`."""
        if not ckpt_path.exists():
            return 0
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = payload.get("model_state_dict") or payload.get("model_state") or payload
        own = self.vae.state_dict()
        matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        if matched:
            own.update(matched)
            self.vae.load_state_dict(own)
        return len(matched)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            self.vae.eval()
            with torch.no_grad():
                mu, _ = self.vae.encode(x)
        else:
            mu, _ = self.vae.encode(x)
        return self.head(mu).squeeze(-1)


class HybridDrugNet(nn.Module):
    """W2 HybridNeuMF adapted for (drug_idx, cond_idx, 64-D clinical features).

    Preserves the exact internal `mlp_tower` (181 -> 128 -> 64 -> 32) and `fusion_head`
    (96 -> 1) dimensions of `src/model.py::HybridNeuMF` so pretrained collaborative
    interaction layers from `checkpoints/model_best.pt` transfer 1-to-1.
    """

    def __init__(
        self,
        n_drugs: int,
        n_conditions: int,
        feature_dim: int = FEATURE_DIM,
        gmf_dim: int = 64,
        mlp_emb_dim: int = 32,
        clinical_proj_dim: int = 21,
        mlp_hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout_rate: float = 0.30,
    ) -> None:
        super().__init__()
        self.n_drugs = int(n_drugs)
        self.n_conditions = int(n_conditions)
        self.gmf_dim = int(gmf_dim)
        self.mlp_emb_dim = int(mlp_emb_dim)

        self.drug_gmf_factors = nn.Embedding(self.n_drugs, self.gmf_dim, padding_idx=0)
        self.cond_gmf_factors = nn.Embedding(self.n_conditions, self.gmf_dim, padding_idx=0)
        self.drug_mlp_factors = nn.Embedding(self.n_drugs, self.mlp_emb_dim, padding_idx=0)
        self.cond_mlp_factors = nn.Embedding(self.n_conditions, self.mlp_emb_dim, padding_idx=0)
        self.drug_bias = nn.Embedding(self.n_drugs, 1, padding_idx=0)
        self.cond_bias = nn.Embedding(self.n_conditions, 1, padding_idx=0)

        # Maps 64-D clinical vector into the 21-D side-feature slot of HybridNeuMF (16+2+3=21)
        self.clinical_proj = nn.Sequential(
            nn.Linear(feature_dim, clinical_proj_dim),
            nn.LayerNorm(clinical_proj_dim),
            nn.GELU(),
        )
        # Also include a direct residual skip from the full 64-D text/prior profile for rich NLP fidelity
        self.clinical_skip = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1),
        )

        mlp_in_dim = self.mlp_emb_dim * 3 + self.gmf_dim + clinical_proj_dim  # 96 + 64 + 21 = 181
        layers: list[nn.Module] = []
        prev_dim = mlp_in_dim
        for h_dim in mlp_hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(dropout_rate),
                ]
            )
            prev_dim = h_dim
        self.mlp_tower = nn.Sequential(*layers)
        self.fusion_head = nn.Linear(self.gmf_dim + prev_dim, 1)
        self.gmf_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (self.drug_gmf_factors, self.cond_gmf_factors, self.drug_mlp_factors, self.cond_mlp_factors):
            nn.init.normal_(emb.weight, mean=0.0, std=0.03)
            with torch.no_grad():
                emb.weight[0].zero_()
        nn.init.zeros_(self.drug_bias.weight)
        nn.init.zeros_(self.cond_bias.weight)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def load_w2_neumf_backbone(self, ckpt_path: Path, device: torch.device) -> int:
        """Transfer `mlp_tower` and `fusion_head` tensors from W2 `checkpoints/model_best.pt`."""
        if not ckpt_path.exists():
            return 0
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = payload.get("model_state_dict") or payload
        own = self.state_dict()
        matched = {
            k: v
            for k, v in state.items()
            if (k.startswith("mlp_tower.") or k.startswith("fusion_head."))
            and k in own
            and own[k].shape == v.shape
        }
        if matched:
            own.update(matched)
            self.load_state_dict(own)
        return len(matched)

    def set_backbone_frozen(self, freeze: bool) -> None:
        for p in self.mlp_tower.parameters():
            p.requires_grad = not freeze

    def forward(
        self,
        x_feat: torch.Tensor,
        drug_idx: torch.Tensor | None = None,
        cond_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if drug_idx is None:
            drug_idx = torch.zeros(x_feat.size(0), dtype=torch.long, device=x_feat.device)
        if cond_idx is None:
            cond_idx = torch.zeros(x_feat.size(0), dtype=torch.long, device=x_feat.device)

        d_gmf = self.drug_gmf_factors(drug_idx)
        c_gmf = self.cond_gmf_factors(cond_idx)
        gmf_inter = d_gmf * c_gmf

        d_mlp = self.drug_mlp_factors(drug_idx)
        c_mlp = self.cond_mlp_factors(cond_idx)
        c_proj = self.clinical_proj(x_feat)

        tower_in = torch.cat([d_mlp, c_mlp, d_mlp * c_mlp, gmf_inter, c_proj], dim=-1)
        tower_out = self.mlp_tower(tower_in)
        fused = torch.cat([self.gmf_scale * gmf_inter, tower_out], dim=-1)
        logit = (
            self.fusion_head(fused).squeeze(-1)
            + self.clinical_skip(x_feat).squeeze(-1)
            + self.drug_bias(drug_idx).squeeze(-1)
            + self.cond_bias(cond_idx).squeeze(-1)
        )
        return logit


# ---------------------------------------------------------------------------
# 3. Domain-Adaptive Autoencoder Pretraining & Classifier Training Loops
# ---------------------------------------------------------------------------
def pretrain_medical_autoencoder(
    X_train: np.ndarray,
    device: torch.device,
    z_dim: int = 16,
    epochs: int = 15,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = SEED,
) -> tuple[StandardAutoencoder, list[float]]:
    """Unsupervised domain-adaptive pretraining of StandardAutoencoder on unlabeled X_train."""
    set_transfer_seeds(seed)
    ae = StandardAutoencoder(input_dim=X_train.shape[1], hidden_dims=(128, 64), z_dim=z_dim, dropout_rate=0.10).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-5)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(X_train) > batch_size,
    )
    losses: list[float] = []
    for _ in range(epochs):
        ae.train()
        tot = 0.0
        nb = 0
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            x_hat, _ = ae(bx, noise_std=0.05)
            loss = nn.functional.mse_loss(x_hat, bx)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        losses.append(round(tot / max(nb, 1), 5))
    return ae, losses


def train_medical_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    drug_train: np.ndarray | None = None,
    cond_train: np.ndarray | None = None,
    drug_val: np.ndarray | None = None,
    cond_val: np.ndarray | None = None,
    use_class_weights: bool = True,
    epochs: int = 18,
    warmup_frozen_epochs: int = 0,
    batch_size: int = 1024,
    lr: float = 1e-3,
    fine_tune_lr: float = 4e-4,
    is_hybrid: bool = False,
    seed: int = SEED,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train scratch or two-phase domain-transferred PyTorch classifiers with best-val-AUC selection."""
    set_transfer_seeds(seed)
    model = model.to(device)

    pos_w = compute_pos_weight(y_train) if use_class_weights else 1.0
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device)
    )

    x_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    if is_hybrid and drug_train is not None and cond_train is not None:
        ds = TensorDataset(
            x_tr_t,
            torch.tensor(drug_train, dtype=torch.long),
            torch.tensor(cond_train, dtype=torch.long),
            y_tr_t,
        )
    else:
        ds = TensorDataset(x_tr_t, y_tr_t)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(X_train) > batch_size)

    def _make_opt(cur_lr: float):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cur_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        return opt, sched

    if warmup_frozen_epochs > 0:
        if hasattr(model, "set_frozen"):
            model.set_frozen(True)
        elif hasattr(model, "set_backbone_frozen"):
            model.set_backbone_frozen(True)

    optimizer, scheduler = _make_opt(lr)
    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: dict[str, list[float]] = {"train_loss": [], "val_auc": []}

    for ep in range(1, epochs + 1):
        if warmup_frozen_epochs > 0 and ep == warmup_frozen_epochs + 1:
            if hasattr(model, "set_frozen"):
                model.set_frozen(False)
            elif hasattr(model, "set_backbone_frozen"):
                model.set_backbone_frozen(False)
            optimizer, scheduler = _make_opt(fine_tune_lr)

        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in loader:
            optimizer.zero_grad()
            if is_hybrid and len(batch) == 4:
                bx, bd, bc, by = [b.to(device) for b in batch]
                logits = model(bx, bd, bc)
            else:
                bx, by = batch[0].to(device), batch[-1].to(device)
                logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_probs = predict_proba(model, X_val, device, drug_val, cond_val, is_hybrid=is_hybrid)
        val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
        history["train_loss"].append(round(total_loss / max(n_batches, 1), 4))
        history["val_auc"].append(round(val_auc, 4))

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    drug_idx: np.ndarray | None = None,
    cond_idx: np.ndarray | None = None,
    is_hybrid: bool = False,
    batch_size: int = 4096,
) -> np.ndarray:
    """Batched sigmoid probability inference."""
    model.eval()
    probs = []
    n = len(X)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bx = torch.tensor(X[start:end], dtype=torch.float32, device=device)
        if is_hybrid and drug_idx is not None and cond_idx is not None:
            bd = torch.tensor(drug_idx[start:end], dtype=torch.long, device=device)
            bc = torch.tensor(cond_idx[start:end], dtype=torch.long, device=device)
            logits = model(bx, bd, bc)
        else:
            logits = model(bx)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# 4. Workshop 5 Generative Balancing (cGAN and WGAN-GP on Clinical Profiles)
# ---------------------------------------------------------------------------
def train_medical_cgan(
    X_train: np.ndarray,
    y_train: np.ndarray,
    gan_lo: np.ndarray,
    gan_span: np.ndarray,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 2e-4,
    seed: int = SEED,
) -> tuple[ConditionalGenerator, list[dict[str, float]]]:
    """Train W5 `ConditionalGenerator` on [-1, 1] scaled clinical vectors."""
    set_transfer_seeds(seed)
    X_gan = scale_to_gan(X_train, gan_lo, gan_span)
    G = ConditionalGenerator(NOISE_DIM, DATA_DIM, n_classes=2, hidden=256).to(device)
    D = ConditionalDiscriminator(DATA_DIM, n_classes=2, hidden=256).to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    ds = TensorDataset(
        torch.tensor(X_gan, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(X_gan) > batch_size)
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        G.train()
        D.train()
        d_sum = g_sum = 0.0
        nb = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            bs = bx.size(0)
            z = torch.randn(bs, NOISE_DIM, device=device)
            fake = G(z, by).detach()
            opt_d.zero_grad()
            loss_d = bce(D(bx, by), torch.full((bs,), 0.9, device=device)) + bce(
                D(fake, by), torch.zeros(bs, device=device)
            )
            loss_d.backward()
            opt_d.step()

            z2 = torch.randn(bs, NOISE_DIM, device=device)
            gen = G(z2, by)
            opt_g.zero_grad()
            loss_g = bce(D(gen, by), torch.ones(bs, device=device))
            loss_g.backward()
            opt_g.step()
            d_sum += float(loss_d.item())
            g_sum += float(loss_g.item())
            nb += 1
        history.append(
            {
                "epoch": ep,
                "d_loss": round(d_sum / max(nb, 1), 4),
                "g_loss": round(g_sum / max(nb, 1), 4),
            }
        )
    return G, history


def train_medical_minority_wgan_gp(
    X_minority: np.ndarray,
    gan_lo: np.ndarray,
    gan_span: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-4,
    lambda_gp: float = 10.0,
    n_critic: int = 4,
    seed: int = SEED,
) -> tuple[Generator, list[dict[str, float]]]:
    """Train W5 `Generator` + `Critic` (WGAN-GP) specifically on minority clinical profiles."""
    set_transfer_seeds(seed)
    X_gan = scale_to_gan(X_minority, gan_lo, gan_span)
    G = Generator(NOISE_DIM, DATA_DIM, hidden=256).to(device)
    C = Critic(DATA_DIM, hidden=256).to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.0, 0.9))

    loader = DataLoader(
        TensorDataset(torch.tensor(X_gan, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(X_gan) > batch_size,
    )
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        G.train()
        C.train()
        c_sum = g_sum = 0.0
        nc = ng = 0
        for step, (real,) in enumerate(loader):
            real = real.to(device)
            bs = real.size(0)
            z = torch.randn(bs, NOISE_DIM, device=device)
            fake = G(z).detach()

            eps = torch.rand(bs, 1, device=device)
            interp = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
            c_interp = C(interp)
            grads = torch.autograd.grad(
                outputs=c_interp.sum(),
                inputs=interp,
                create_graph=True,
                retain_graph=True,
            )[0]
            gp = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()

            opt_c.zero_grad()
            loss_c = C(fake).mean() - C(real).mean() + lambda_gp * gp
            loss_c.backward()
            opt_c.step()
            c_sum += float(loss_c.item())
            nc += 1

            if (step + 1) % n_critic == 0:
                z2 = torch.randn(bs, NOISE_DIM, device=device)
                opt_g.zero_grad()
                loss_g = -C(G(z2)).mean()
                loss_g.backward()
                opt_g.step()
                g_sum += float(loss_g.item())
                ng += 1

        history.append(
            {
                "epoch": ep,
                "c_loss": round(c_sum / max(nc, 1), 4),
                "g_loss": round(g_sum / max(ng, 1), 4),
            }
        )
    return G, history


def augment_minority_with_generator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    generator: nn.Module,
    gan_lo: np.ndarray,
    gan_span: np.ndarray,
    device: torch.device,
    conditional: bool = True,
    target_ratio: float = 1.0,
    seed: int = SEED,
    return_synthetic: bool = False,
) -> tuple[np.ndarray, ...]:
    """Synthesize minority clinical samples via cGAN or WGAN-GP and unscale to 64-D space.

    With `return_synthetic=True` also returns the synthetic block alone (for two-sample audits).
    """
    set_transfer_seeds(seed)
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    min_label = 1 if n_pos < n_neg else 0
    maj_count = max(n_pos, n_neg)
    min_count = min(n_pos, n_neg)
    n_syn = max(0, int(round(maj_count * target_ratio)) - min_count)
    if n_syn == 0:
        empty = np.zeros((0, X_train.shape[1]), dtype=np.float32)
        return (X_train, y_train, empty) if return_synthetic else (X_train, y_train)

    generator.eval()
    syn_batches = []
    rem = n_syn
    while rem > 0:
        b = min(4096, rem)
        with torch.no_grad():
            if conditional:
                xg = generator.sample(b, min_label, device).cpu().numpy()
            else:
                xg = generator.sample(b, device).cpu().numpy()
        syn_batches.append(unscale_from_gan(xg, gan_lo, gan_span))
        rem -= b

    X_syn = np.vstack(syn_batches).astype(np.float32)
    # Snap indicator columns [56:64] to clean one-hot indicators for medical validity
    if X_syn.shape[1] >= 64:
        ind_block = X_syn[:, 56:64]
        winners = np.argmax(ind_block, axis=1)
        clean_ind = np.zeros_like(ind_block)
        # Reconstruct standardized indicator values from real training columns
        col_hi = X_train[:, 56:64].max(axis=0)
        col_lo = X_train[:, 56:64].min(axis=0)
        clean_ind[:, :] = col_lo
        for row_i, w_col in enumerate(winners):
            clean_ind[row_i, w_col] = col_hi[w_col]
        X_syn[:, 56:64] = clean_ind

    y_syn = np.full(n_syn, min_label, dtype=np.int64)
    X_aug = np.vstack([X_train, X_syn]).astype(np.float32)
    y_aug = np.concatenate([y_train, y_syn]).astype(np.int64)
    perm = np.random.default_rng(seed).permutation(len(y_aug))
    if return_synthetic:
        return X_aug[perm], y_aug[perm], X_syn
    return X_aug[perm], y_aug[perm]
