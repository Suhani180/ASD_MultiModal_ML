# training/train_motor.py

import os
import sys
import numpy as np
import pandas as pd

# --------------------------------------------------
# Fix project root imports
# --------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

from models.lstm_models import LSTMClassifier
from utils.config import PROCESSED_DATA_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# Load motor data
# --------------------------------------------------
def load_motor_data():
    path = os.path.join(PROCESSED_DATA_DIR, "motor_features.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(
            "motor_features.csv not found. Run preprocessing first."
        )

    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError("motor_features.csv must contain a 'label' column")

    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # Safety check
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("NaN or Inf detected in motor input features")

    return X, y


# --------------------------------------------------
# Training routine
# --------------------------------------------------
def train():
    X, y = load_motor_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # LSTM expects 3D input
    X_train = X_train[:, None, :]
    X_test = X_test[:, None, :]

    train_ds = TensorDataset(
        torch.tensor(X_train),
        torch.tensor(y_train)
    )
    test_ds = TensorDataset(
        torch.tensor(X_test),
        torch.tensor(y_test)
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)

    model = LSTMClassifier(
        input_dim=X_train.shape[2],
        hidden_dim=64,
        num_layers=1,
        num_classes=2
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------
    for epoch in range(20):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)

            if torch.isnan(loss):
                raise ValueError("NaN loss detected during training")

            loss.backward()

            # Prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/20 | "
            f"Loss={total_loss / len(train_loader):.4f}"
        )

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------
    model.eval()
    preds, probs = [], []

    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            p = torch.softmax(logits, dim=1)[:, 1]

            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            probs.extend(p.cpu().numpy())

    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"\nMotor LSTM → F1={f1:.3f}, AUC={auc:.3f}")

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------
    save_dir = os.path.join(PROJECT_ROOT, "models", "saved")
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "motor_lstm.pt")
    torch.save(model.state_dict(), save_path)

    print(f"Model saved to {save_path}")


# --------------------------------------------------
if __name__ == "__main__":
    train()