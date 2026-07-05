"""
02_preprocessing_churn.py
Cleans missing total_charges, encodes categoricals, creates train/test split.
Saves processed arrays for modeling script.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

df = pd.read_csv("telecom_churn_dataset.csv")

# ---------------------------------------------------------------
# 1. Handle missing total_charges (impute as monthly_charges * tenure)
# ---------------------------------------------------------------
missing_mask = df["total_charges"].isna()
print(f"Missing total_charges before: {missing_mask.sum()}")

df["was_imputed"] = missing_mask.astype(int)
df.loc[missing_mask, "total_charges"] = (
    df.loc[missing_mask, "monthly_charges"] * df.loc[missing_mask, "tenure_months"]
)

print(f"Missing total_charges after: {df['total_charges'].isna().sum()}")

# ---------------------------------------------------------------
# 2. Drop identifier, separate target
# ---------------------------------------------------------------
df = df.drop(columns=["customer_id"])
df["churn"] = (df["churn"] == "Yes").astype(int)  # 1 = churned

# ---------------------------------------------------------------
# 3. Encode categoricals
# ---------------------------------------------------------------
binary_cols = ["gender", "partner", "dependents", "phone_service", "paperless_billing"]
for col in binary_cols:
    df[col] = LabelEncoder().fit_transform(df[col])  # 2 categories -> 0/1

multi_cat_cols = [
    "multiple_lines", "internet_service", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies",
    "contract_type", "payment_method"
]
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

# ---------------------------------------------------------------
# 4. Train/test split (stratified — churn is imbalanced ~37/63)
# ---------------------------------------------------------------
X = df.drop(columns=["churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain shape:", X_train.shape, " Test shape:", X_test.shape)
print("Train churn rate:", y_train.mean().round(3), " Test churn rate:", y_test.mean().round(3))

# ---------------------------------------------------------------
# 5. Save for modeling script
# ---------------------------------------------------------------
joblib.dump((X_train, X_test, y_train, y_test), "churn_train_test.pkl")
print("\nSaved processed splits to churn_train_test.pkl")
print("Feature count:", X.shape[1])