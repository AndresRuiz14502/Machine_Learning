"""Workshop 6 — Domain Transfer Architectures (W2-W5 -> Medical Drug Review Domain).

Implements three domain transfer strategies from Workshops 2-5:
  1. W4 Autoencoder Feature Reuse & Fine-Tuning (`TransferredAEClassifier`):
     Reuses the 64-D StandardAutoencoder encoder from src/autoencoder.py, either
     frozen (feature reuse) or fine-tuned end-to-end on clinical drug reviews.
  2. W5 Tabular Classifier (`ClinicalMLP`):
     Adapted from src/augment_and_retrain.py LikeClassifier over the 64-D clinical vectors.
  3. W2 Architecture Modification (`HybridDrugNet`):
     Adapts HybridNeuMF's dual collaborative + content branches from
     (user_idx, movie_idx, genres) to (drug_idx, condition_idx, clinical_64d_features).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.autoencoder import StandardAutoencoder
from src.medical_preprocessing import FEATURE_DIM, SEED, compute_pos_weight


class ClinicalMLP(nn.Module):
    """W5-adapted tabular MLP classifier over 64-D clinical feature vectors."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dims: tuple[int, ...] = (128, 64), dropout: float = 0.25):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TransferredAEClassifier(nn.Module):
    """W4 StandardAutoencoder encoder transferred to clinical outcome classification."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        z_dim: int = 16,
        freeze_encoder: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.autoencoder = StandardAutoencoder(input_dim=input_dim, hidden_dims=(128, 64), z_dim=z_dim)
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            for p in self.autoencoder.encoder.parameters():
                p.requires_grad = False

        self.head = nn.Sequential(
            nn.Linear(z_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def load_pretrained_encoder(self, ckpt_path: Path, device: torch.device) -> bool:
        """Load W4 autoencoder weights if checkpoint exists and shapes match."""
        if not ckpt_path.exists():
            return False
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = payload.get("model_state", payload)
        own_state = self.autoencoder.state_dict()
        matched = {k: v for k, v in state.items() if k in own_state and own_state[k].shape == v.shape}
        if not matched:
            return False
        own_state.update(matched)
        self.autoencoder.load_state_dict(own_state)
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            self.autoencoder.eval()
            with torch.no_grad():
                z = self.autoencoder.encode(x)
        else:
            z = self.autoencoder.encode(x)
        return self.head(z).squeeze(-1)


class HybridDrugNet(nn.Module):
    """W2 HybridNeuMF-inspired dual-branch architecture adapted for (drug, condition, 64-D features)."""

    def __init__(
        self,
        n_drugs: int,
        n_conditions: int,
        feature_dim: int = FEATURE_DIM,
        emb_dim: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.drug_emb = nn.Embedding(n_drugs, emb_dim)
        self.cond_emb = nn.Embedding(n_conditions, emb_dim)
        self.drug_bias = nn.Embedding(n_drugs, 1)
        self.cond_bias = nn.Embedding(n_conditions, 1)

        in_dim = emb_dim * 2 + feature_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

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

        d_e = self.drug_emb(drug_idx)
        c_e = self.cond_emb(cond_idx)
        fused = torch.cat([d_e, c_e, x_feat], dim=-1)
        logit = self.mlp(fused).squeeze(-1)
        return logit + self.drug_bias(drug_idx).squeeze(-1) + self.cond_bias(cond_idx).squeeze(-1)


def pretrain_medical_autoencoder(
    X_train: np.ndarray,
    device: torch.device,
    z_dim: int = 16,
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> StandardAutoencoder:
    """Pretrain StandardAutoencoder on medical 64-D training features for transfer."""
    torch.manual_seed(SEED)
    ae = StandardAutoencoder(input_dim=X_train.shape[1], hidden_dims=(128, 64), z_dim=z_dim).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr, weight_decay=1e-5)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(X_train) > batch_size,
    )
    ae.train()
    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            x_hat, _ = ae(bx)
            loss = nn.functional.mse_loss(x_hat, bx)
            loss.backward()
            opt.step()
    return ae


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
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 1e-3,
    is_hybrid: bool = False,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train a transferred or scratch clinical classifier with early stopping on val AUC."""
    torch.manual_seed(SEED)
    model = model.to(device)

    pos_w = compute_pos_weight(y_train) if use_class_weights else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-5)

    x_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    if is_hybrid and drug_train is not None and cond_train is not None:
        d_tr_t = torch.tensor(drug_train, dtype=torch.long)
        c_tr_t = torch.tensor(cond_train, dtype=torch.long)
        ds = TensorDataset(x_tr_t, d_tr_t, c_tr_t, y_tr_t)
    else:
        ds = TensorDataset(x_tr_t, y_tr_t)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(X_train) > batch_size)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: dict[str, list[float]] = {"train_loss": [], "val_auc": []}

    for _ in range(epochs):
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
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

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
    batch_size: int = 2048,
) -> np.ndarray:
    """Run batched inference and return calibrated sigmoid probabilities."""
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
