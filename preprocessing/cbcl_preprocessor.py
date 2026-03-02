import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from utils.validators import validate_dataframe


class CBCLPreprocessor:
    """
    Robust CBCL preprocessing.
    Handles:
    - HTML artifacts (<b></b>)
    - Entirely-empty columns
    - Mixed dtypes
    - Small clinical datasets
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")

    def preprocess(self, df, dataset_name="cbcl"):
        # ----------------------------------
        # Basic validation
        # ----------------------------------
        validate_dataframe(df, dataset_name)

        df = df.copy()

        # ----------------------------------
        # Clean common string / HTML artifacts
        # ----------------------------------
        df = df.replace(
            to_replace=[
                "<b></b>", "<b>", "</b>", " ", "", "NA", "N/A"
            ],
            value=np.nan
        )

        # ----------------------------------
        # Force numeric conversion
        # ----------------------------------
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # ----------------------------------
        # DROP columns that are entirely NaN
        # ----------------------------------
        df = df.dropna(axis=1, how="all")

        if df.shape[1] == 0:
            raise ValueError(
                "CBCL dataset has no usable numeric columns after cleaning"
            )

        numeric_cols = df.columns.tolist()

        # ----------------------------------
        # Impute (safe now)
        # ----------------------------------
        df_imputed = self.imputer.fit_transform(df)

        df = pd.DataFrame(
            df_imputed,
            columns=numeric_cols,
            index=df.index
        )

        # ----------------------------------
        # Scale (only if meaningful)
        # ----------------------------------
        if len(df) > 1:
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        else:
            df[numeric_cols] = df[numeric_cols].astype(float)

        return df