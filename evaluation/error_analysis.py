import pandas as pd
import numpy as np

def error_analysis(y_true, y_pred, X, output_path):
    errors = X.copy()
    errors["true"] = y_true
    errors["pred"] = y_pred
    errors["error"] = errors["true"] != errors["pred"]

    false_pos = errors[(errors.true == 0) & (errors.pred == 1)]
    false_neg = errors[(errors.true == 1) & (errors.pred == 0)]

    false_pos.to_csv(f"{output_path}/false_positives.csv", index=False)
    false_neg.to_csv(f"{output_path}/false_negatives.csv", index=False)

    print(f"False Positives: {len(false_pos)}")
    print(f"False Negatives: {len(false_neg)}")