"""
01_eda_churn.py
EDA for telecom churn dataset: churn rate by segment, correlations, distributions.
Run after generating telecom_churn_dataset.csv.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
sns.set_style("whitegrid")

df = pd.read_csv("telecom_churn_dataset.csv")

print("Shape:", df.shape)
print("\nChurn distribution:\n", df["churn"].value_counts(normalize=True).round(3))

# ---------------------------------------------------------------
# 1. Churn rate by categorical segments
# ---------------------------------------------------------------
segment_cols = [
    "contract_type", "payment_method", "internet_service",
    "tech_support", "online_security", "senior_citizen",
    "partner", "paperless_billing"
]

print("\n--- Churn rate by segment ---")
for col in segment_cols:
    rate = df.groupby(col)["churn"].apply(lambda x: (x == "Yes").mean()).round(3)
    print(f"\n{col}:\n{rate}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, col in zip(axes.flatten(), ["contract_type", "payment_method", "internet_service", "tech_support"]):
    rate = df.groupby(col)["churn"].apply(lambda x: (x == "Yes").mean()).sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=ax, palette="Reds_r")
    ax.set_title(f"Churn Rate by {col}")
    ax.set_ylabel("Churn Rate")
    ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("eda_churn_by_segment.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 2. Numeric distributions: tenure & charges by churn
# ---------------------------------------------------------------
num_cols = ["tenure_months", "monthly_charges", "total_charges",
            "num_customer_service_calls", "satisfaction_score"]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flatten(), num_cols):
    sns.kdeplot(data=df, x=col, hue="churn", fill=True, common_norm=False, ax=ax)
    ax.set_title(f"{col} distribution by churn")
axes.flatten()[-1].axis("off")
plt.tight_layout()
plt.savefig("eda_numeric_distributions.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. Correlation heatmap (numeric features + churn as 0/1)
# ---------------------------------------------------------------
df_corr = df.copy()
df_corr["churn_flag"] = (df_corr["churn"] == "Yes").astype(int)

numeric_for_corr = [
    "tenure_months", "monthly_charges", "total_charges",
    "avg_monthly_usage_gb", "num_customer_service_calls",
    "late_payments_last_6m", "satisfaction_score", "senior_citizen",
    "churn_flag"
]

corr = df_corr[numeric_for_corr].corr().round(2)
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Heatmap (numeric features vs churn)")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=150)
plt.close()

print("\nCorrelation with churn_flag (sorted):")
print(corr["churn_flag"].sort_values(ascending=False))

print("\nSaved plots: eda_churn_by_segment.png, eda_numeric_distributions.png, eda_correlation_heatmap.png")