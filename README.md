# Customer Churn Prediction

An end-to-end machine learning project to predict customer churn for a telecom company — covering data exploration, feature engineering, model training, and evaluation.

## Problem Statement

Customer churn (when customers stop using a service) is a major cost driver for telecom companies. This project builds a predictive model to identify customers likely to churn, enabling the business to take proactive retention actions.

## Dataset

**Telco Customer Churn** — IBM Sample Dataset  
Source: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
7,043 customers · 21 features · Binary target: `Churn` (Yes/No)

## Project Structure
```
customer-churn-prediction/
├── data/                    # Place dataset here (see setup)
├── outputs/
│   ├── eda/                 # EDA visualizations
│   ├── models/              # Saved best model
│   └── evaluation/          # Model evaluation plots
├── data_loader.py           # Data loading & initial exploration
├── eda.py                   # Exploratory data analysis
├── preprocessing.py         # Cleaning, feature engineering, encoding
├── model.py                 # Model training & comparison
├── evaluate.py              # Evaluation plots
├── main.py                  # Full pipeline runner
└── requirements.txt
```

## Models Compared

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.8048 | 0.5902 | 0.8464 |
| Random Forest | 0.7899 | 0.5608 | 0.8187 |
| XGBoost | 0.7764 | 0.5361 | 0.8208 |

✅ **Best Model: Logistic Regression (ROC-AUC: 0.8464)**

## Key Features Engineered

- `AvgMonthlySpend` — TotalCharges / tenure ratio
- `NumServices` — total number of subscribed services

## Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/Jana-sri/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Rename it to `telco_churn.csv`
- Place it in the `data/` folder

### 4. Run the full pipeline
```bash
python main.py
```

## Tech Stack

`Python` `Pandas` `NumPy` `Scikit-learn` `XGBoost` `Matplotlib` `Seaborn`
