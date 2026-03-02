# training/train_tabular.py

import os
import sys
import pandas as pd
import numpy as np

# --------------------------------------------------
# FIX PROJECT ROOT IMPORTS
# --------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from imblearn.over_sampling import SMOTE

from models.classical_models import (
    build_random_forest,
    build_svm,
    build_xgboost,
    build_rf_regressor,
    build_svr,
    build_xgb_regressor
)

from utils.metrics import classification_metrics
from utils.model_utils import save_model
from utils.config import PROCESSED_DATA_DIR


# --------------------------------------------------
# OUTPUT DIRECTORY
# --------------------------------------------------
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "saved")
os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------
# CLASSIFICATION MODELS
# --------------------------------------------------
CLASSIFICATION_MODELS = {
    "random_forest": build_random_forest(),
    "svm": build_svm(),
    "xgboost": build_xgboost()
}


# --------------------------------------------------
# REGRESSION MODELS
# --------------------------------------------------
REGRESSION_MODELS = {
    "rf_regressor": build_rf_regressor(),
    "svr": build_svr(),
    "xgb_regressor": build_xgb_regressor()
}


# ==================================================
# CLASSIFICATION TRAINING
# ==================================================
def train_classification(X, y, dataset_name):
    print(f"\n=== Classification training on {dataset_name} ===")

    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for model_name, model in CLASSIFICATION_MODELS.items():
        print(f"\n--- Model: {model_name} ---")

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            # ---- Handle imbalance safely ----
            try:
                smote = SMOTE(random_state=42)
                X_train, y_train = smote.fit_resample(X_train, y_train)
            except ValueError:
                pass  # very small folds

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            metrics = classification_metrics(y_test, y_pred, y_proba)

            print(
                f"[{model_name}] Fold {fold}: "
                f"F1={metrics['f1']:.3f}, "
                f"AUC={metrics['roc_auc']:.3f}"
            )

        save_model(
            model,
            os.path.join(
                MODEL_DIR,
                f"{dataset_name}_{model_name}.joblib"
            )
        )


# ==================================================
# REGRESSION TRAINING
# ==================================================
def train_regression(X, y, dataset_name):
    print(f"\n=== Regression training on {dataset_name} ===")

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for model_name, model in REGRESSION_MODELS.items():
        print(f"\n--- Model: {model_name} ---")

        for fold, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            print(
                f"[{model_name}] Fold {fold}: "
                f"MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}"
            )

        save_model(
            model,
            os.path.join(
                MODEL_DIR,
                f"{dataset_name}_{model_name}.joblib"
            )
        )


# ==================================================
# MAIN
# ==================================================
def main():
    datasets = [
        "autism_child.csv",
        "autism_adolescent.csv",
        "autism_adult.csv",
        "autism_realistic.csv"
    ]

    for base in datasets:
        X_path = os.path.join(PROCESSED_DATA_DIR, f"{base}_X.csv")
        y_path = os.path.join(PROCESSED_DATA_DIR, f"{base}_y.csv")

        if not os.path.exists(X_path) or not os.path.exists(y_path):
            print(f"⚠️  Skipping {base} (processed files missing)")
            continue

        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).squeeze()

        # ----------------------------------
        # Task detection
        # ----------------------------------
        if y.nunique() > 10:
            train_regression(X, y, base.replace(".csv", ""))
        else:
            train_classification(X, y, base.replace(".csv", ""))


if __name__ == "__main__":
    main()