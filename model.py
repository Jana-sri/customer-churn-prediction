"""
model.py
--------
Trains and compares multiple ML models for churn prediction:
- Logistic Regression (baseline)
- Random Forest
- XGBoost

Saves the best model to 'outputs/models/'.
"""

import os
import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

from preprocessing import preprocess

OUTPUT_DIR = "outputs/models"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42,
                                  use_label_encoder=False, eval_metric="logloss")
    }


def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = get_models()
    results = []
    trained_models = {}

    print("\n=== Model Training & Evaluation ===\n")
    print(f"{'Model':<25} {'Accuracy':>10} {'F1 Score':>10} {'ROC-AUC':>10}")
    print("-" * 60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_prob)

        results.append({"Model": name, "Accuracy": acc, "F1 Score": f1, "ROC-AUC": roc})
        trained_models[name] = model

        print(f"{name:<25} {acc:>10.4f} {f1:>10.4f} {roc:>10.4f}")

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)

    # Best model
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"\nBest Model: {best_name} (ROC-AUC: {results_df.iloc[0]['ROC-AUC']:.4f})")

    # Detailed report for best model
    y_pred_best = best_model.predict(X_test)
    print(f"\n--- Classification Report: {best_name} ---")
    print(classification_report(y_test, y_pred_best, target_names=["No Churn", "Churn"]))

    # Save best model
    model_path = f"{OUTPUT_DIR}/best_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": best_model, "name": best_name}, f)
    print(f"Best model saved to '{model_path}'")

    return trained_models, results_df, best_model, best_name


def load_best_model():
    model_path = f"{OUTPUT_DIR}/best_model.pkl"
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["name"]


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = preprocess()
    trained_models, results_df, best_model, best_name = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )
    print("\n=== All Model Results ===")
    print(results_df.to_string(index=False))
