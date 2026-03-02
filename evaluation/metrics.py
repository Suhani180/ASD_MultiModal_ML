# evaluation/metrics.py

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error
)

# =========================================================
# CLASSIFICATION METRICS
# =========================================================

def classification_metrics(y_true, y_pred, y_proba=None):
    """
    Computes standard classification metrics with safety checks.

    Parameters
    ----------
    y_true : array-like
        Ground truth labels
    y_pred : array-like
        Predicted class labels
    y_proba : array-like, optional
        Predicted probabilities for positive class

    Returns
    -------
    dict
        Dictionary of metrics
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred)
    }

    if y_proba is not None:
        y_proba = np.asarray(y_proba)

        # ROC-AUC requires both classes present
        if len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        else:
            metrics["roc_auc"] = np.nan

    return metrics


# =========================================================
# REGRESSION METRICS (CBCL / Behavioral Prediction)
# =========================================================

def regression_metrics(y_true, y_pred):
    """
    Computes regression metrics safely.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like

    Returns
    -------
    dict
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred))
    }


# =========================================================
# PRETTY PRINT (OPTIONAL)
# =========================================================

def print_metrics(metrics_dict, title=None):
    if title:
        print(f"\n=== {title} ===")

    for key, value in metrics_dict.items():
        if key == "confusion_matrix":
            print(f"{key}:\n{value}")
        else:
            print(f"{key}: {value:.4f}")