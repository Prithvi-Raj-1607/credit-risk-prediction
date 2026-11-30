
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

import joblib
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_random_forest.pkl"
X_TEST_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "data" / "processed" / "y_test.csv"

REPORT_PATH = BASE_DIR / "reports" / "fairness_metrics.csv"


def evaluate_group(y_true, y_pred):
    """Calculate performance and error rates for one group."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Records": len(y_true),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "False Positive Rate": fp / (fp + tn) if (fp + tn) else 0,
        "False Negative Rate": fn / (fn + tp) if (fn + tp) else 0,
        "Prediction Rate": np.mean(y_pred)
    }


def main():

    print("========== MODEL FAIRNESS EVALUATION ==========")

    # Load test data
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze()

    # Keep SEX only for fairness auditing
    if "SEX" not in X_test.columns:
        raise ValueError(
            "SEX column is missing from X_test.csv. "
            "It is required for fairness auditing."
        )

    sex_groups = X_test["SEX"].copy()

    # Remove fields not used by the model
    features = X_test.drop(
        columns=["ID", "SEX", "EDUCATION", "MARRIAGE"],
        errors="ignore"
    )

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Generate predictions using the existing model
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    # Evaluate each sensitive group
    results = []

    for group in sorted(sex_groups.dropna().unique()):

        mask = sex_groups == group

        metrics = evaluate_group(
            y_test[mask],
            predictions[mask]
        )

        metrics["Group"] = f"SEX = {group}"
        results.append(metrics)

    # Create results table
    results_df = pd.DataFrame(results).set_index("Group")

    # Display results
    print("\n========== GROUP-WISE PERFORMANCE ==========")
    print(results_df.round(4).to_string())

    # Save results
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORT_PATH)

    print(f"\nFairness report saved to: {REPORT_PATH}")

    print(
        "\nNote: This is a group-level fairness audit. "
        "Differences do not by themselves prove discrimination."
    )


if __name__ == "__main__":
    main()
