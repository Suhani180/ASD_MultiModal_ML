import joblib
import pandas as pd
import numpy as np
from utils.metrics import classification_metrics

def evaluate_model(model_path, X_path, y_path, name):
    model = joblib.load(model_path)
    X = pd.read_csv(X_path)
    y = pd.read_csv(y_path).squeeze()

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    metrics = classification_metrics(y, preds, probs)

    print(f"\n=== {name} RESULTS ===")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"{k}: {v:.3f}")

    return metrics