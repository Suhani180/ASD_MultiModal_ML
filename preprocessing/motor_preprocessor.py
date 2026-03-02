# preprocessing/motor_preprocessor.py

import os
import numpy as np
import pandas as pd
from utils.config import PROCESSED_DATA_DIR


class MotorPreprocessor:
    """
    Robust motor feature preprocessing with NaN safety
    """

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Normalize column names
        df.columns = [c.strip().lower() for c in df.columns]

        # Select numeric columns
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if not numeric_cols:
            raise ValueError("Motor dataset has no numeric columns")

        # Treat each row as one subject
        feats = df[numeric_cols].copy()
        feats.insert(0, "id", range(len(feats)))

        # Replace inf and NaN
        feats.replace([np.inf, -np.inf], np.nan, inplace=True)
        feats = feats.fillna(feats.median(numeric_only=True))

        if feats.isna().any().any():
            raise ValueError("NaN values remain in motor features")

        # Load ASD labels
        label_path = os.path.join(
            PROCESSED_DATA_DIR,
            "autism_child.csv_y.csv"
        )

        if not os.path.exists(label_path):
            raise FileNotFoundError(
                "ASD labels not found. Run tabular preprocessing first."
            )

        labels = pd.read_csv(label_path).reset_index(drop=True)

        # Align lengths safely
        min_len = min(len(feats), len(labels))
        feats = feats.iloc[:min_len].copy()
        labels = labels.iloc[:min_len].copy()

        feats["label"] = labels.iloc[:, 0].astype(int).values

        return feats