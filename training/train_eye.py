# training/train_eye.py

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from models.lstm_models import GRUClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_eye_data():
    X = pd.read_csv("data/processed/eye_features.csv").values.astype(np.float32)

    y = pd.read_csv(
        "data/processed/autism_child.csv_y.csv"
    ).values.squeeze()

    n = min(len(X), len(y))
    X, y = X[:n], y[:n]

    # Add time dimension
    X = X[:, None, :]

    if not np.isfinite(X).all():
        raise ValueError("NaN or Inf found in eye features")

    return X, y


def train():
    X, y = load_eye_data()

    print(f"Eye samples available: {len(X)}")

    # -------- SMALL DATASET SAFETY --------
    if len(X) < 5:
        print("⚠️ Very small eye dataset → training & evaluating on full data")

        X_train = torch.tensor(X).to(DEVICE)
        y_train = torch.tensor(y).long().to(DEVICE)
        X_test, y_test = X_train, y_train

    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        X_train = torch.tensor(X_train).to(DEVICE)
        y_train = torch.tensor(y_train).long().to(DEVICE)
        X_test = torch.tensor(X_test).to(DEVICE)
        y_test = torch.tensor(y_test).long().to(DEVICE)

    model = GRUClassifier(input_dim=X_train.shape[2]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 21):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}/20 | Loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()

    f1 = f1_score(y_test.cpu(), preds)
    auc = roc_auc_score(y_test.cpu(), probs)

    print(f"\nEye GRU → F1={f1:.3f}, AUC={auc:.3f}")

    torch.save(model.state_dict(), "models/saved/eye_gru.pt")
    print("Model saved to models/saved/eye_gru.pt")


if __name__ == "__main__":
    train()