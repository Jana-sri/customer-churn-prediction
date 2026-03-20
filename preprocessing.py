"""
preprocessing.py
----------------
Cleans and preprocesses the Telco churn dataset for ML modeling.
Handles missing values, encodes categoricals, and scales numericals.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from data_loader import load_data


def clean_data(df):
    df = df.copy()

    # Drop customerID — not useful for prediction
    df.drop(columns=["customerID"], inplace=True)

    # Fix TotalCharges (loaded as object due to spaces)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill missing TotalCharges with median
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Drop any remaining rows with NaN
    df = df.dropna()

    print(f"After cleaning: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def feature_engineering(df):
    df = df.copy()

    # New feature: average monthly spend relative to tenure
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

    # New feature: number of services subscribed
    service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity",
                    "OnlineBackup", "DeviceProtection", "TechSupport",
                    "StreamingTV", "StreamingMovies"]
    df["NumServices"] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v == "Yes"), axis=1
    )

    print("Feature engineering done: added 'AvgMonthlySpend' and 'NumServices'")
    return df


def encode_features(df):
    df = df.copy()

    # Binary encode target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # Binary columns — map Yes/No to 1/0
    binary_cols = ["gender", "Partner", "Dependents", "PhoneService",
                   "PaperlessBilling"]
    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})

    # Multi-class columns — label encode
    multi_cols = ["MultipleLines", "InternetService", "OnlineSecurity",
                  "OnlineBackup", "DeviceProtection", "TechSupport",
                  "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"]
    le = LabelEncoder()
    for col in multi_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    print("Encoding done.")
    return df


def scale_and_split(df, test_size=0.2, random_state=42):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Scale numerical features
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumServices"]
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    print(f"Churn rate in train: {y_train.mean():.2%} | test: {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test, scaler


def preprocess():
    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)
    df = encode_features(df)
    X_train, X_test, y_train, y_test, scaler = scale_and_split(df)
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    print("\n=== Running Preprocessing ===\n")
    preprocess()
    print("\nPreprocessing complete!")