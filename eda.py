"""
eda.py
------
Exploratory Data Analysis for the Telco Customer Churn dataset.
Generates visualizations saved to the 'outputs/eda/' folder.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from data_loader import load_data

OUTPUT_DIR = "outputs/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


def plot_churn_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Count plot
    churn_counts = df["Churn"].value_counts()
    axes[0].bar(churn_counts.index, churn_counts.values, color=["#4CAF50", "#F44336"])
    axes[0].set_title("Churn Count")
    axes[0].set_xlabel("Churn")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(churn_counts.values):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")

    # Pie chart
    axes[1].pie(churn_counts.values, labels=churn_counts.index, autopct="%1.1f%%",
                colors=["#4CAF50", "#F44336"], startangle=90)
    axes[1].set_title("Churn Percentage")

    plt.suptitle("Customer Churn Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/churn_distribution.png", dpi=150)
    plt.close()
    print("Saved: churn_distribution.png")


def plot_numerical_features(df):
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    # Fix TotalCharges (it may be loaded as object)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for i, col in enumerate(num_cols):
        sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=axes[i],
                     palette={"No": "#4CAF50", "Yes": "#F44336"})
        axes[i].set_title(f"{col} Distribution by Churn")

    plt.suptitle("Numerical Features vs Churn", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/numerical_features.png", dpi=150)
    plt.close()
    print("Saved: numerical_features.png")


def plot_categorical_features(df):
    cat_cols = ["gender", "SeniorCitizen", "Partner", "Dependents",
                "PhoneService", "InternetService", "Contract",
                "PaymentMethod", "PaperlessBilling"]

    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        churn_rate = df.groupby(col)["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index()
        churn_rate.columns = [col, "ChurnRate"]
        sns.barplot(data=churn_rate, x=col, y="ChurnRate", ax=axes[i], palette="Reds")
        axes[i].set_title(f"Churn Rate by {col}")
        axes[i].set_ylabel("Churn Rate (%)")
        axes[i].tick_params(axis="x", rotation=20)

    plt.suptitle("Churn Rate by Categorical Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/categorical_features.png", dpi=150)
    plt.close()
    print("Saved: categorical_features.png")


def plot_correlation_heatmap(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df_numeric = df[["tenure", "MonthlyCharges", "TotalCharges"]].copy()
    df_numeric["Churn"] = (df["Churn"] == "Yes").astype(int)

    plt.figure(figsize=(8, 6))
    sns.heatmap(df_numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                square=True, linewidths=0.5)
    plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=150)
    plt.close()
    print("Saved: correlation_heatmap.png")


def plot_tenure_vs_churn(df):
    plt.figure(figsize=(12, 5))
    sns.boxplot(data=df, x="Churn", y="tenure",
                palette={"No": "#4CAF50", "Yes": "#F44336"})
    plt.title("Customer Tenure vs Churn", fontsize=14, fontweight="bold")
    plt.xlabel("Churn")
    plt.ylabel("Tenure (months)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/tenure_vs_churn.png", dpi=150)
    plt.close()
    print("Saved: tenure_vs_churn.png")


def run_eda():
    print("\n=== Running Exploratory Data Analysis ===\n")
    df = load_data()

    plot_churn_distribution(df)
    plot_numerical_features(df)
    plot_categorical_features(df)
    plot_correlation_heatmap(df)
    plot_tenure_vs_churn(df)

    print(f"\nAll EDA plots saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    run_eda()
