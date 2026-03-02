# feature_engineering/temporal_features.py

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

class TemporalFeatureEngineer:
    """
    Feature engineering for time-series signals (motor / eye-tracking).
    Produces fixed-length statistical descriptors.
    """

    def __init__(self):
        pass

    def extract(self, sequence_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts temporal statistics from a sequence.

        Parameters
        ----------
        sequence_df : pd.DataFrame
            Time-series data (rows=time, cols=signals)

        Returns
        -------
        pd.DataFrame
            One-row DataFrame of engineered features
        """

        if sequence_df.empty:
            raise ValueError("TemporalFeatureEngineer received empty sequence")

        numeric_cols = sequence_df.select_dtypes(include=np.number).columns

        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns in temporal data")

        features = {}

        for col in numeric_cols:
            x = sequence_df[col].values

            # Remove NaNs safely
            x = np.nan_to_num(x)

            features[f"{col}_mean"] = np.mean(x)
            features[f"{col}_std"] = np.std(x)
            features[f"{col}_min"] = np.min(x)
            features[f"{col}_max"] = np.max(x)
            features[f"{col}_energy"] = np.sum(x ** 2)
            features[f"{col}_skew"] = skew(x)
            features[f"{col}_kurtosis"] = kurtosis(x)

            # Temporal dynamics
            diff = np.diff(x)
            features[f"{col}_diff_mean"] = np.mean(diff)
            features[f"{col}_diff_std"] = np.std(diff)

        return pd.DataFrame([features])