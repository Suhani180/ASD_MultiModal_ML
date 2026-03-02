# models/classical_models.py

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor


# =====================================================
# CLASSIFICATION MODELS
# =====================================================

def build_random_forest():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )


def build_svm():
    return SVC(
        kernel="rbf",
        probability=True,
        C=1.0,
        gamma="scale",
        random_state=42
    )


def build_xgboost():
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42
    )


# =====================================================
# REGRESSION MODELS
# =====================================================

def build_rf_regressor():
    return RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )


def build_svr():
    return SVR(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )


def build_xgb_regressor():
    return XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )