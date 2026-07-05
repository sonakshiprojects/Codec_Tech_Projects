"""
03_modeling_churn.py
Trains Logistic Regression, Random Forest, XGBoost.
Evaluates: accuracy, recall, ROC-AUC, confusion matrix.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from xgboost import XGBClassifier

X_train, X_test, y_train, y_test = joblib.load("churn_train_test.pkl")

results = {}

# ---------------------------------------------------------------
# 1. Logistic Regression (scaled — baseline / interpretability)
# ---------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
log_reg.fit(X_train_scaled, y_train)
lr_probs = log_reg.predict_proba(X_test_scaled)[:, 1]
lr_preds = log_reg.predict(X_test_scaled)
results["Logistic Regression"] = (y_test, lr_preds, lr_probs)

# ---------------------------------------------------------------
# 2. Random Forest
# ---------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, class_weight="balanced",
    random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_test)[:, 1]
rf_preds = rf.predict(X_test)
results["Random Forest"] = (y_test, rf_preds, rf_probs)

# ---------------------------------------------------------------
# 3. XGBoost
# ---------------------------------------------------------------
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()  # handle imbalance
xgb = XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
    random_state=42, use_label_encoder=False
)
xgb.fit(X_train, y_train)
xgb_probs = xgb.predict_proba(X_test)[:, 1]
xgb_preds = xgb.predict(X_test)
results["XGBoost"] = (y_test, xgb_preds, xgb_probs)

# ---------------------------------------------------------------
# 4. Evaluation table
# ---------------------------------------------------------------
metrics_summary = []
for name, (y_true, preds, probs) in results.items():
    metrics_summary.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, preds), 3),
        "Precision": round(precision_score(y_true, preds), 3),
        "Recall": round(recall_score(y_true, preds), 3),
        "F1": round(f1_score(y_true, preds), 3),
        "ROC-AUC": round(roc_auc_score(y_true, probs), 3),
    })

metrics_df = pd.DataFrame(metrics_summary)
print("\n=== Model Comparison ===")
print(metrics_df.to_string(index=False))
metrics_df.to_csv("model_comparison_metrics.csv", index=False)

# ---------------------------------------------------------------
# 5. Confusion matrices
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, (y_true, preds, probs)) in zip(axes, results.items()):
    cm = confusion_matrix(y_true, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 6. ROC curves
# ---------------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, (y_true, preds, probs) in results.items():
    fpr, tpr, _ = roc_curve(y_true, probs)
    auc = roc_auc_score(y_true, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Churn Models")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 7. Detailed classification report for best model (by recall)
# ---------------------------------------------------------------
best_model = metrics_df.sort_values("Recall", ascending=False).iloc[0]["Model"]
y_true, preds, probs = results[best_model]
print(f"\n=== Detailed report: {best_model} (highest recall — prioritized since missing a churner is costlier) ===")
print(classification_report(y_true, preds, target_names=["No Churn", "Churn"]))

# ---------------------------------------------------------------
# 8. Feature importance (Random Forest / XGBoost)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (name, model) in zip(axes, [("Random Forest", rf), ("XGBoost", xgb)]):
    importances = pd.Series(model.feature_importances_, index=X_train.columns)
    importances.nlargest(10).sort_values().plot(kind="barh", ax=ax, color="teal")
    ax.set_title(f"Top 10 Features — {name}")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

print("\nSaved: model_comparison_metrics.csv, confusion_matrices.png, roc_curves.png, feature_importance.png")