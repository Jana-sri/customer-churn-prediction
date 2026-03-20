"""
data_loader.py
--------------
Downloads and performs initial exploration of the Telco Customer Churn dataset.
Dataset source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import pandas as pd
import os

DATA_PATH = "data/telco_churn.csv"


def download_instructions():
    print("=" * 60)
    print("DATASET SETUP")
    print("=" * 60)
    print("1. Go to: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    print("2. Download 'WA_Fn-UseC_-Telco-Customer-Churn.csv'")
    print("3. Rename it to 'telco_churn.csv'")
    print("4. Place it inside a folder called 'data/' in this project")
    print("=" * 60)


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        download_instructions()
        raise FileNotFoundError(f"Dataset not found at '{path}'. Please follow the setup instructions above.")

    df = pd.read_csv(path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")
    return df


def explore_data(df):
    print("=" * 60)
    print("BASIC DATA EXPLORATION")
    print("=" * 60)

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values found.")

    print("\n--- Churn Distribution ---")
    churn_counts = df["Churn"].value_counts()
    churn_pct = df["Churn"].value_counts(normalize=True) * 100
    print(pd.DataFrame({"Count": churn_counts, "Percentage": churn_pct.round(2)}))

    print("\n--- Numerical Summary ---")
    print(df.describe())

    return df


if __name__ == "__main__":
    df = load_data()
    explore_data(df)
