import os
from utils.data_loader import load_csv, load_excel
from preprocessing.tabular_preprocessor import TabularPreprocessor
from preprocessing.motor_preprocessor import MotorPreprocessor
from preprocessing.eye_preprocessor import EyeTrackingPreprocessor
from preprocessing.cbcl_preprocessor import CBCLPreprocessor
from utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

# --------------------------------------------------
# Setup
# --------------------------------------------------
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
tabular = TabularPreprocessor()

# --------------------------------------------------
# TABULAR ASD DATASETS (CSV)
# --------------------------------------------------
tabular_datasets = [
    "autism_child.csv",
    "autism_adolescent.csv",
    "autism_adult.csv",
    "autism_realistic.csv"
]

for file in tabular_datasets:
    df = load_csv(os.path.join(RAW_DATA_DIR, file), file)

    X, y = tabular.preprocess(df, file)

    X.to_csv(
        os.path.join(PROCESSED_DATA_DIR, f"{file}_X.csv"),
        index=False
    )
    y.to_csv(
        os.path.join(PROCESSED_DATA_DIR, f"{file}_y.csv"),
        index=False
    )

# --------------------------------------------------
# CLINICAL MATCHED DATA (EXCEL)
# --------------------------------------------------
clinical_df = load_excel(
    os.path.join(RAW_DATA_DIR, "clinical_matched.xlsx"),
    "clinical_matched"
)

clinical_df.to_csv(
    os.path.join(PROCESSED_DATA_DIR, "clinical_matched_processed.csv"),
    index=False
)

# --------------------------------------------------
# MOTOR PATTERN DATA
# --------------------------------------------------
motor_df = load_csv(
    os.path.join(RAW_DATA_DIR, "motor_pattern.csv"),
    "motor"
)

MotorPreprocessor().preprocess(motor_df).to_csv(
    os.path.join(PROCESSED_DATA_DIR, "motor_features.csv"),
    index=False
)

# --------------------------------------------------
# EYE TRACKING DATA
# --------------------------------------------------
eye_df = load_csv(
    os.path.join(RAW_DATA_DIR, "eye_tracking.csv"),
    "eye"
)

EyeTrackingPreprocessor().preprocess(eye_df).to_csv(
    os.path.join(PROCESSED_DATA_DIR, "eye_features.csv"),
    index=False
)

# --------------------------------------------------
# CBCL DATA (EXCEL)
# --------------------------------------------------
cbcl_df = load_excel(
    os.path.join(RAW_DATA_DIR, "cbcl.xlsx"),
    "cbcl"
)

CBCLPreprocessor().preprocess(cbcl_df).to_csv(
    os.path.join(PROCESSED_DATA_DIR, "cbcl_processed.csv"),
    index=False
)

print("✅ Preprocessing completed successfully.")