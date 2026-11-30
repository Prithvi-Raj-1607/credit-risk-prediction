
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.database import get_labeled_predictions


def calculate_performance_metrics():

    records = get_labeled_predictions(limit=10000)

    if not records:
        return {
            "status": "Insufficient Data",
            "message": "No labeled predictions are available.",
            "total_labeled_records": 0
        }

    df = pd.DataFrame(records)

    y_true = df["actual_default"].astype(int)
    y_pred = df["predicted_class"].astype(int)

    y_probability = (
        df["default_probability"].astype(float) / 100
    )

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(y_true, y_pred, zero_division=0), 4
        )
    }

    # ROC-AUC requires both actual classes.
    if y_true.nunique() == 2:
        metrics["roc_auc"] = round(
            roc_auc_score(y_true, y_probability), 4
        )
    else:
        metrics["roc_auc"] = None

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    return {
        "status": "Available",
        "total_labeled_records": len(df),
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "roc_auc_note": (
            None if metrics["roc_auc"] is not None
            else "ROC-AUC requires both actual classes."
        )
    }


if __name__ == "__main__":

    result = calculate_performance_metrics()

    print("\n========== MODEL PERFORMANCE MONITORING ==========")

    print("Status:", result["status"])
    print("Labeled records:", result["total_labeled_records"])

    if "metrics" in result:
        print("\nMetrics:")

        for name, value in result["metrics"].items():
            print(f"{name}: {value}")

        print("\nConfusion Matrix:")
        print(np.array(result["confusion_matrix"]))

    else:
        print(result["message"])
