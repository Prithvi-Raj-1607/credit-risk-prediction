
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# 1. Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# 2. Exclude sensitive and redundant features
X_test = X_test.drop(
    columns=["SEX", "EDUCATION", "MARRIAGE"]
)

# 3. Load tuned models
models = {
    "Tuned Random Forest": joblib.load(
        "models/best_random_forest.pkl"
    ),
    "Tuned XGBoost": joblib.load(
        "models/best_xgboost.pkl"
    )
}

results = []

# 4. Evaluate each model
for name, model in models.items():

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    })

# 5. Compare models
comparison = pd.DataFrame(results)

print("\n========== TUNED MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

# 6. Save results
os.makedirs("reports", exist_ok=True)

comparison.to_csv(
    "reports/tuned_model_comparison.csv",
    index=False
)

print("\nComparison saved to reports/tuned_model_comparison.csv")
