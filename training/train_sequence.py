import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def train_sequence_model(
    model,
    X,
    y,
    epochs=40,
    batch_size=32,
    lr=1e-3,
    patience=7
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    train_ds = SequenceDataset(X_train, y_train)
    val_ds = SequenceDataset(X_val, y_val)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_auc = 0
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb).squeeze()
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # ---- Validation ----
        model.eval()
        y_true, y_scores = [], []

        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                logits = model(xb).squeeze()
                probs = torch.sigmoid(logits).cpu().numpy()

                y_scores.extend(probs)
                y_true.extend(yb.numpy())

        auc = roc_auc_score(y_true, y_scores)
        print(f"Epoch {epoch+1} | Loss {train_loss:.3f} | Val AUC {auc:.3f}")

        # ---- Early stopping ----
        if auc > best_auc:
            best_auc = auc
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered")
            break

    model.load_state_dict(best_state)
    return model