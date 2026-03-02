import joblib
import pandas as pd
import numpy as np

def analyze_fusion_weights(model_path):
    fusion_model = joblib.load(model_path)
    weights = fusion_model.meta_model.coef_[0]

    modalities = [
        "RandomForest_Tabular",
        "XGBoost_Tabular",
        "Motor_LSTM",
        "Eye_GRU"
    ]

    df = pd.DataFrame({
        "Modality": modalities,
        "Weight": weights,
        "AbsWeight": np.abs(weights)
    }).sort_values("AbsWeight", ascending=False)

    print("\n=== MODALITY CONTRIBUTION ===")
    print(df)

    return df