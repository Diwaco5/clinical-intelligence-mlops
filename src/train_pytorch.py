# Run this install line once if mlflow is not already installed in your Colab runtime:
!pip install -q mlflow

import os
import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

# ==========================================
# 1. REPRODUCIBILITY & LOAD GOLD PARQUET
# ==========================================
torch.manual_seed(42)
np.random.seed(42)

gold_df = pd.read_parquet("data/gold/patient_features_gold.parquet")

feature_cols = [
    "heart_rate", "map_mmhg", "lactate_mmol", "shock_index",
    "hr_6h_mean", "hr_6h_max", "map_6h_min",
    "lactate_6h_mean", "shock_index_6h_mean",
    "lactate_1h_delta", "hr_1h_delta"
]
target_col = "deterioration_label"

# ==========================================
# 2. PATIENT-GROUPED SPLIT (Zero Data Leakage)
# ==========================================
# GroupShuffleSplit ensures all 24 hours of a patient stay together in train OR val
splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, val_idx = next(splitter.split(gold_df, gold_df[target_col], groups=gold_df["patient_id"]))

train_df = gold_df.iloc[train_idx].copy()
val_df = gold_df.iloc[val_idx].copy()

scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[feature_cols])
y_train = train_df[target_col].values.astype(np.float32)

X_val = scaler.transform(val_df[feature_cols])
y_val = val_df[target_col].values.astype(np.float32)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train)),
    batch_size=64,
    shuffle=True,
)

print(f"Train rows: {len(train_df)} ({train_df['patient_id'].nunique()} patients) | Val rows: {len(val_df)} ({val_df['patient_id'].nunique()} patients)")

# ==========================================
# 3. PYTORCH CLINICAL RISK CLASSIFIER (MLP)
# ==========================================
class ClinicalRiskNet(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  # Outputs raw logits for BCEWithLogitsLoss
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

model = ClinicalRiskNet(in_features=len(feature_cols))

# Handle ~20% positive class imbalance with pos_weight
num_pos = float(y_train.sum())
num_neg = float(len(y_train) - num_pos)
pos_weight = torch.tensor([num_neg / max(1.0, num_pos)], dtype=torch.float32)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# ==========================================
# 4. TRAIN & LOG EXPERIMENT IN MLFLOW
# ==========================================
mlflow.set_experiment("Clinical-Intelligence-PyTorch-Risk")

EPOCHS = 15
with mlflow.start_run(run_name="pytorch_mlp_6h_window"):
    mlflow.log_params({
        "model_type": "ClinicalRiskNet_MLP",
        "epochs": EPOCHS,
        "batch_size": 64,
        "lr": 1e-3,
        "pos_weight": round(float(pos_weight.item()), 2),
        "num_features": len(feature_cols),
    })

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)

        avg_loss = total_loss / len(train_df)
        mlflow.log_metric("train_loss", avg_loss, step=epoch)

    # Evaluate on unseen validation patients
    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(X_val, dtype=torch.float32))
        val_probs = torch.sigmoid(val_logits).numpy()

    pr_auc = average_precision_score(y_val, val_probs)
    roc_auc = roc_auc_score(y_val, val_probs)
    f1 = f1_score(y_val, (val_probs >= 0.50).astype(int))

    mlflow.log_metrics({
        "val_pr_auc": round(float(pr_auc), 4),
        "val_roc_auc": round(float(roc_auc), 4),
        "val_f1_at_0_5": round(float(f1), 4),
    })

    # Save scaler + PyTorch weights locally and log to MLflow
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump({"scaler": scaler, "features": feature_cols}, "artifacts/preprocessor.joblib")
    torch.save(model.state_dict(), "artifacts/clinical_risk_net.pt")
    mlflow.log_artifact("artifacts/preprocessor.joblib")
    mlflow.pytorch.log_model(model, artifact_path="pytorch_model")

print(f"\nValidation Results -> PR-AUC: {pr_auc:.3f} | ROC-AUC: {roc_auc:.3f} | F1 (@0.50): {f1:.3f}")

# Preview top highest-risk validation patients at Hour 18
val_df["predicted_risk"] = val_probs.round(3)
print("\nSample Validation Predictions at Hour 18:")
print(
    val_df[val_df["hour"] == 18][["patient_id", "lactate_mmol", "shock_index", "deterioration_label", "predicted_risk"]]
    .sort_values("predicted_risk", ascending=False)
    .head(6)
    .to_string(index=False)
)
