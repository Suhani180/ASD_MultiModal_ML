import numpy as np
from sklearn.linear_model import LogisticRegression

class LateFusionModel:
    """
    Takes probability outputs from multiple modality models
    and learns an optimal combination.
    """

    def __init__(self):
        self.meta_model = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        )

    def fit(self, modality_probs, y):
        """
        modality_probs: shape (N, M)
        y: shape (N,)
        """
        if np.isnan(modality_probs).any():
            modality_probs = np.nan_to_num(modality_probs)

        self.meta_model.fit(modality_probs, y)

    def predict(self, modality_probs):
        modality_probs = np.nan_to_num(modality_probs)
        return self.meta_model.predict(modality_probs)

    def predict_proba(self, modality_probs):
        modality_probs = np.nan_to_num(modality_probs)
        return self.meta_model.predict_proba(modality_probs)[:, 1]