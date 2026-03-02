import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from utils.validators import validate_dataframe, detect_label_column
from utils.config import POSSIBLE_LABEL_COLUMNS


class TabularPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_encoders = {}
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")

    def preprocess(self, df: pd.DataFrame, dataset_name="tabular"):
        """
        Preprocess tabular ASD datasets.

        Returns
        -------
        X : pd.DataFrame
            Preprocessed feature matrix
        y : pd.Series
            Encoded target labels (ALWAYS pandas Series)
        """

        # -----------------------------
        # Validation & cleanup
        # -----------------------------
        validate_dataframe(df, dataset_name)

        df = df.copy()
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # -----------------------------
        # Detect label column
        # -----------------------------
        label_col = detect_label_column(df, POSSIBLE_LABEL_COLUMNS)

        y = df[label_col]
        X = df.drop(columns=[label_col])

        # -----------------------------
        # Encode target (SAFE)
        # -----------------------------
        if y.dtype == object or str(y.dtype).startswith("category"):
            y_encoded = self.label_encoder.fit_transform(y.astype(str))
            y = pd.Series(
                y_encoded,
                name=label_col,
                index=df.index
            )
        else:
            # Ensure pandas Series even if numeric
            y = pd.Series(
                y.values,
                name=label_col,
                index=df.index
            )

        # -----------------------------
        # Separate feature types
        # -----------------------------
        num_cols = X.select_dtypes(include=np.number).columns.tolist()
        cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

        # -----------------------------
        # Imputation
        # -----------------------------
        if num_cols:
            X[num_cols] = self.num_imputer.fit_transform(X[num_cols])

        if cat_cols:
            X[cat_cols] = self.cat_imputer.fit_transform(X[cat_cols])

        # -----------------------------
        # Scaling
        # -----------------------------
        if num_cols:
            X[num_cols] = self.scaler.fit_transform(X[num_cols])

        # -----------------------------
        # Encode categorical features
        # -----------------------------
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.feature_encoders[col] = le

        return X, y