import pandas as pd
import numpy as np
from utils.validators import validate_dataframe


class EyeTrackingPreprocessor:
    """
    Robust eye-tracking preprocessing with safe entropy computation.
    Handles NaNs, constant signals, and sensor dropout.
    """

    def preprocess(self, df, dataset_name="eye"):
        validate_dataframe(df, dataset_name)

        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) == 0:
            raise ValueError("Eye tracking dataset has no numeric columns")

        features = {}

        for col in numeric_cols:
            x = df[col].values

            # -----------------------------
            # Clean signal
            # -----------------------------
            x = np.asarray(x, dtype=float)
            x = x[np.isfinite(x)]  # remove NaN / inf

            # -----------------------------
            # If signal is empty or constant
            # -----------------------------
            if len(x) < 2 or np.all(x == x[0]):
                features[f"{col}_mean"] = np.nanmean(x) if len(x) > 0 else 0.0
                features[f"{col}_std"] = 0.0
                features[f"{col}_entropy"] = 0.0
                continue

            # -----------------------------
            # Normal statistics
            # -----------------------------
            features[f"{col}_mean"] = np.mean(x)
            features[f"{col}_std"] = np.std(x)

            # -----------------------------
            # Safe entropy
            # -----------------------------
            features[f"{col}_entropy"] = self._safe_entropy(x)

        return pd.DataFrame([features])

    def _safe_entropy(self, x):
        """
        Computes entropy safely.
        Returns 0.0 if entropy is undefined.
        """
        try:
            hist, _ = np.histogram(x, bins=20, density=True)

            # Remove zero bins
            hist = hist[hist > 0]

            if len(hist) == 0:
                return 0.0

            return -np.sum(hist * np.log(hist))
        except Exception:
            return 0.0