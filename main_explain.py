from explainability.shap_analysis import SHAPExplainer

MODEL_PATH = "models/saved/autism_child_random_forest.joblib"
DATA_PATH = "data/processed/autism_child.csv_X.csv"

if __name__ == "__main__":
    explainer = SHAPExplainer(
        model_path=MODEL_PATH,
        data_path=DATA_PATH,
        max_display=15
    )

    explainer.explain()