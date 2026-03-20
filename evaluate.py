"""
evaluate.py
-----------
Generates evaluation plots for the best model:
- Confusion Matrix
- ROC Curve
- Feature Importance (top 15 features)

Saves all plots to 'outputs/evaluation/'.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd

from preprocessing import preprocess
from model import train_and_evaluate

OUTPUT_DIR = "outputs/evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


def plot_confusion_matrix(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved: confusion_matrix.png")


def plot_roc_curve(trained_models, X_test, y_test):
    plt.figure(figsize=(9, 7))
    colors = ["#2196F3", "#4CAF50", "#F44336"]

    for (name, model), color in zip(trained_models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve — All Models", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curve.png", dpi=150)
    plt.close()
    print("Saved: roc_curve.png")


def plot_feature_importance(model, feature_names, model_name, top_n=15):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        print(f"Feature importance not available for {model_name}")
        return

    feat_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, 7))
    sns.barplot(data=feat_df, x="Importance", y="Feature", palette="Blues_r")
    plt.title(f"Top {top_n} Feature Importances — {model_name}", fontsize=13, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150)
    plt.close()
    print("Saved: feature_importance.png")


def plot_model_comparison(results_df):
    metrics = ["Accuracy", "F1 Score", "ROC-AUC"]
    x = np.arange(len(results_df))
    width = 0.25
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, results_df[metric], width, label=metric, color=color, alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(results_df["Model"])
    ax.set_ylim(0, 1.1)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/model_comparison.png", dpi=150)
    plt.close()
    print("Saved: model_comparison.png")


def run_evaluation():
    print("\n=== Running Model Evaluation ===\n")
    X_train, X_test, y_train, y_test, scaler = preprocess()
    trained_models, results_df, best_model, best_name = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    plot_confusion_matrix(best_model, X_test, y_test, best_name)
    plot_roc_curve(trained_models, X_test, y_test)
    plot_feature_importance(best_model, X_test.columns.tolist(), best_name)
    plot_model_comparison(results_df)

    print(f"\nAll evaluation plots saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    run_evaluation()
