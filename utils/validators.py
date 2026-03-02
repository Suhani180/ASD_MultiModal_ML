import pandas as pd
import numpy as np
from utils.config import MIN_ROWS_REQUIRED, MAX_MISSING_RATIO

# =====================================================
# DATAFRAME VALIDATION
# =====================================================
def validate_dataframe(df: pd.DataFrame, name="dataset"):
    """
    Validates a DataFrame before processing.
    Allows smaller datasets for clinical / CBCL data.
    """

    if df is None:
        raise ValueError(f"{name}: DataFrame is None")

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name}: Input is not a pandas DataFrame")

    if df.empty:
        raise ValueError(f"{name}: DataFrame is empty")

    # ----------------------------------
    # Dataset-aware row validation
    # ----------------------------------
    name_lower = name.lower()

    if "cbcl" in name_lower or "clinical" in name_lower:
        min_rows = 1   # allow very small clinical datasets
    else:
        min_rows = 20  # ASD screening datasets

    if len(df) < min_rows:
        raise ValueError(
            f"{name}: Too few rows ({len(df)} < {min_rows})"
        )

    # ----------------------------------
    # Missing value check
    # ----------------------------------
    missing_ratio = df.isna().mean().mean()
    if missing_ratio > MAX_MISSING_RATIO:
        raise ValueError(
            f"{name}: Excessive missing values ({missing_ratio:.2f})"
        )

    return True


# =====================================================
# LABEL COLUMN DETECTION (ROBUST & FAIL-SAFE)
# =====================================================
def detect_label_column(df: pd.DataFrame, candidates):
    """
    Detects the label column in a robust, real-world-safe manner.

    Priority:
    1. Exact match from known candidates
    2. Heuristic match (contains 'class' or 'asd')
    3. Fallback to last column (with warning)

    NEVER crashes preprocessing.
    """

    df_cols_lower = [c.lower() for c in df.columns]

    # 1️⃣ Exact match
    for col in candidates:
        if col.lower() in df_cols_lower:
            return df.columns[df_cols_lower.index(col.lower())]

    # 2️⃣ Heuristic match
    for col in df.columns:
        col_l = col.lower()
        if "class" in col_l or "asd" in col_l:
            print(
                f"⚠️  Heuristic label detection: using '{col}' as label"
            )
            return col

    # 3️⃣ Fallback (last column)
    print(
        f"⚠️  Fallback label detection: using last column "
        f"'{df.columns[-1]}' as label"
    )
    return df.columns[-1]


# =====================================================
# NUMERIC COLUMN VALIDATION
# =====================================================
def validate_numeric_columns(df: pd.DataFrame):
    """
    Ensures DataFrame has numeric columns.
    """
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns detected in dataset")
    return numeric_cols