"""
main.py
-------
Entry point — runs the full Customer Churn Prediction pipeline:
1. Data loading & exploration
2. EDA visualizations
3. Preprocessing
4. Model training & comparison
5. Evaluation plots
"""

from data_loader import load_data, explore_data
from eda import run_eda
from preprocessing import preprocess
from model import train_and_evaluate
from evaluate import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
    plot_model_comparison
)


def main():
    print("=" * 60)
    print("  CUSTOMER CHURN PREDICTION — FULL PIPELINE")
    print("=" * 60)

    # Step 1: Load & explore
    print("\n[STEP 1] Loading and exploring data...")
    df = load_data()
    explore_data(df)

    # Step 2: EDA
    print("\n[STEP 2] Running EDA...")
    run_eda()

    # Step 3: Preprocessing
    print("\n[STEP 3] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess()

    # Step 4: Train models
    print("\n[STEP 4] Training and comparing models...")
    trained_models, results_df, best_model, best_name = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    # Step 5: Evaluate
    print("\n[STEP 5] Generating evaluation plots...")
    plot_confusion_matrix(best_model, X_test, y_test, best_name)
    plot_roc_curve(trained_models, X_test, y_test)
    plot_feature_importance(best_model, X_test.columns.tolist(), best_name)
    plot_model_comparison(results_df)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print(f"  Best Model: {best_name}")
    print("  Check 'outputs/' folder for all plots and saved model.")
    print("=" * 60)


if __name__ == "__main__":
    main()
