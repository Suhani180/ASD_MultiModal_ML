import shap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


class SHAPExplainer:
    def __init__(self, model_path, data_path, max_display=15):
        self.model_path = model_path
        self.data_path = data_path
        self.max_display = max_display

        self.model = None
        self.X = None
        self.X_used = None
        self.feature_names = None
        self.explainer = None
        self.shap_values = None

        os.makedirs("outputs", exist_ok=True)

    # --------------------------------------------------
    def load(self):
        self.model = joblib.load(self.model_path)
        self.X = pd.read_csv(self.data_path)

        self.X.columns = (
            self.X.columns.str.lower().str.strip().str.replace(" ", "_")
        )

        leakage = ["result", "class", "label", "target"]
        self.X = self.X.drop(columns=[c for c in leakage if c in self.X.columns], errors="ignore")
        self.X = self.X.drop(columns=[c for c in self.X.columns if "id" in c], errors="ignore")

        self.X = self.X.astype(float)
        self.X_used = self.X.copy()
        self.feature_names = list(self.X.columns)

        print(f"Features used: {self.feature_names}")

    # --------------------------------------------------
    def compute_shap(self):
        background = shap.sample(self.X_used, min(100, len(self.X_used)))

        self.explainer = shap.TreeExplainer(
            self.model,
            data=background,
            feature_perturbation="interventional"
        )

        shap_vals = self.explainer.shap_values(
            self.X_used,
            check_additivity=False
        )

        self.shap_values = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

    # --------------------------------------------------
    def summary_plot(self):
        print("📊 SHAP Summary Plot")
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            self.shap_values,
            self.X_used,
            max_display=self.max_display,
            show=False
        )
        plt.savefig("outputs/shap_summary.png", dpi=300, bbox_inches="tight")
        plt.close()

    # --------------------------------------------------
    def bar_plot(self):
        print("📊 SHAP Global Feature Importance")
        plt.figure(figsize=(8, 5))
        shap.summary_plot(
            self.shap_values,
            self.X_used,
            plot_type="bar",
            max_display=self.max_display,
            show=False
        )
        plt.savefig("outputs/shap_bar.png", dpi=300, bbox_inches="tight")
        plt.close()

    # --------------------------------------------------
    def dependence_plots(self):
        print("📈 SHAP Dependence Plots")

        mean_abs = np.abs(self.shap_values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[-5:]

        for idx in reversed(top_idx):
            idx = int(idx)  # ✅ FIX
            feat = self.feature_names[idx]

            plt.figure(figsize=(7, 5))
            shap.dependence_plot(
                feat,
                self.shap_values,
                self.X_used,
                interaction_index=None,
                show=False
            )
            plt.savefig(
                f"outputs/shap_dependence_{feat}.png",
                dpi=300,
                bbox_inches="tight"
            )
            plt.close()

    # --------------------------------------------------
    def local_explanation(self, row_idx=0):
        print("📍 SHAP Local Explanation")
        plt.figure(figsize=(10, 3))
        shap.force_plot(
            self.explainer.expected_value,
            self.shap_values[row_idx],
            self.X_used.iloc[row_idx],
            matplotlib=True,
            show=False
        )
        plt.savefig("outputs/shap_local.png", dpi=300, bbox_inches="tight")
        plt.close()

    # --------------------------------------------------
    def explain(self):
        self.load()
        self.compute_shap()
        self.summary_plot()
        self.bar_plot()
        self.dependence_plots()
        self.local_explanation()