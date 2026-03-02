# feature_engineering/tabular_features.py

import pandas as pd
import numpy as np

class TabularFeatureEngineer:
    """
    Feature engineering for tabular ASD screening datasets.
    Adds interaction, aggregate, and robustness features.
    """

    def __init__(self):
        pass

    def engineer(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Main feature engineering entry point.

        Parameters
        ----------
        X : pd.DataFrame
            Preprocessed tabular features

        Returns
        -------
        pd.DataFrame
            Enhanced feature matrix
        """

        X = X.copy()

        # ---------------------------------------------
        # BASIC SANITY
        # ---------------------------------------------
        if X.empty:
            raise ValueError("TabularFeatureEngineer received empty DataFrame")

        numeric_cols = X.select_dtypes(include=np.number).columns.tolist()

        if len(numeric_cols) == 0:
            return X  # nothing to engineer

        # ---------------------------------------------
        # AGGREGATE FEATURES
        # ---------------------------------------------
        X["num_mean"] = X[numeric_cols].mean(axis=1)
        X["num_std"] = X[numeric_cols].std(axis=1)
        X["num_min"] = X[numeric_cols].min(axis=1)
        X["num_max"] = X[numeric_cols].max(axis=1)

        # ---------------------------------------------
        # VARIABILITY / IRREGULARITY FEATURES
        # ---------------------------------------------
        X["num_range"] = X["num_max"] - X["num_min"]
        X["num_cv"] = X["num_std"] / (X["num_mean"] + 1e-6)

        # ---------------------------------------------
        # PAIRWISE INTERACTION FEATURES (LIMITED)
        # ---------------------------------------------
        # Avoid combinatorial explosion
        top_cols = numeric_cols[:5]

        for i in range(len(top_cols)):
            for j in range(i + 1, len(top_cols)):
                col1, col2 = top_cols[i], top_cols[j]
                X[f"{col1}_x_{col2}"] = X[col1] * X[col2]

        # ---------------------------------------------
        # OUTLIER FLAGS (ROBUSTNESS)
        # ---------------------------------------------
        for col in top_cols:
            q1 = X[col].quantile(0.25)
            q3 = X[col].quantile(0.75)
            iqr = q3 - q1
            X[f"{col}_outlier"] = (
                (X[col] < (q1 - 1.5 * iqr)) |
                (X[col] > (q3 + 1.5 * iqr))
            ).astype(int)

        return X