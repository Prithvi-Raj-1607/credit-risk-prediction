
import os
import joblib
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load training data only
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

# 2. Exclude sensitive and redundant features
X_train = X_train.drop(
    columns=["SEX", "EDUCATION", "MARRIAGE"]
)

# 3. Load tuned models
models = {
    "Random Forest": joblib.load("models/best_random_forest.pkl"),
    "XGBoost": joblib.load("models/best_xgboost.pkl")
}

# Avoid nested parallel processing
for model in models.values():
    model.set_params(model__n_jobs=1)

# 4. Define cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 5. Define thresholds
thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

results = []

# 6. Generate out-of-fold probabilities
for name, model in models.items():

    print("\n" + "=" * 55)
    print(f"{name} - Threshold Analysis")
    print("=" * 55)

    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    # 7. Evaluate different thresholds
    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_train,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_train,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_train,
            predictions,
            zero_division=0
        )

        cm = confusion_matrix(y_train, predictions)

        results.append({
            "Model": name,
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "TN": cm[0, 0],
            "FP": cm[0, 1],
            "FN": cm[1, 0],
            "TP": cm[1, 1]
        })

# 8. Create comparison table
comparison = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========")

for name in models.keys():

    print(f"\n{name}")

    model_results = comparison[
        comparison["Model"] == name
    ]

    print(
        model_results[
            ["Threshold", "Precision", "Recall", "F1 Score"]
        ].round(4).to_string(index=False)
    )

    best_row = model_results.loc[
        model_results["F1 Score"].idxmax()
    ]

    print("\nBest F1 threshold:")
    print(best_row[["Threshold", "Precision", "Recall", "F1 Score"]])

# 9. Save results
os.makedirs("reports", exist_ok=True)

comparison.to_csv(
    "reports/threshold_analysis.csv",
    index=False
)

print("\nThreshold analysis saved successfully!")