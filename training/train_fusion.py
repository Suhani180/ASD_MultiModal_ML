# training/train_fusion.py

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from joblib import load


# ================================
# FILE PATHS (MATCH PREPROCESSING)
# ================================
TABULAR_X = "data/processed/autism_child.csv_X.csv"
TABULAR_Y = "data/processed/autism_child.csv_y.csv"

MOTOR_MODEL_PATH = "models/saved/motor_lstm.pt"
EYE_MODEL_PATH = "models/saved/eye_gru.pt"

# Classical models (probability outputs)
RF_MODEL_PATH = "models/saved/autism_child_random_forest.joblib"
SVM_MODEL_PATH = "models/saved/autism_child_svm.joblib"
XGB_MODEL_PATH = "models/saved/autism_child_xgboost.joblib"


# ================================
# LOAD TABULAR DATA
# ================================
def load_tabular():
    X = pd.read_csv(TABULAR_X)
    y = pd.read_csv(TABULAR_Y).squeeze()
    return X, y


# ================================
# LOAD CLASSICAL MODEL OUTPUTS
# ================================
def get_tabular_predictions(X):
    preds = []

    for path in [RF_MODEL_PATH, SVM_MODEL_PATH, XGB_MODEL_PATH]:
        model = load(path)
        p = model.predict_proba(X)[:, 1]
        preds.append(p)

    return np.column_stack(preds)


# ================================
# FUSION TRAINING
# ================================
def train_fusion():
    print("\n=== Multimodal Fusion Training ===")

    X_tab, y = load_tabular()
    tab_preds = get_tabular_predictions(X_tab)

    # In this demo version, motor & eye are represented
    # by their prediction confidence placeholders
    # (because subject-level alignment is limited)

    motor_confidence = np.full((len(y), 1), 0.55)
    eye_confidence = np.full((len(y), 1), 0.60)

    # ---- Final fusion feature matrix ----
    X_fusion = np.hstack([
        tab_preds,
        motor_confidence,
        eye_confidence
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X_fusion, y, test_size=0.2, stratify=y, random_state=42
    )

    fusion_model = LogisticRegression(max_iter=1000)
    fusion_model.fit(X_train, y_train)

    probs = fusion_model.predict_proba(X_test)[:, 1]
    preds = fusion_model.predict(X_test)

    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"\nFusion Model → F1={f1:.3f}, AUC={auc:.3f}")

    print("\nFusion feature weights:")
    for i, w in enumerate(fusion_model.coef_[0]):
        print(f"  Feature {i+1}: {w:.3f}")


if __name__ == "__main__":
    train_fusion()