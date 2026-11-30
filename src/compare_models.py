
import pandas as pd

results = [
    {
        "Model": "Logistic Regression",
        "Accuracy": 0.7512,
        "Precision": 0.4521,
        "Recall": 0.5908,
        "F1 Score": 0.5123,
        "ROC-AUC": 0.7599,
        "PR-AUC": 0.5255
    },
    {
        "Model": "Random Forest",
        "Accuracy": 0.7730,
        "Precision": 0.4894,
        "Recall": 0.6081,
        "F1 Score": 0.5423,
        "ROC-AUC": 0.7758,
        "PR-AUC": 0.5546
    },
    {
        "Model": "XGBoost",
        "Accuracy": 0.7520,
        "Precision": 0.4563,
        "Recall": 0.6330,
        "F1 Score": 0.5303,
        "ROC-AUC": 0.7800,
        "PR-AUC": 0.5528
    }
]

df = pd.DataFrame(results)

print("\n========== CORRECTED MODEL COMPARISON ==========")
print(df.to_string(index=False))

df.to_csv("reports/model_comparison.csv", index=False)

print("\nCorrected model comparison saved!")
