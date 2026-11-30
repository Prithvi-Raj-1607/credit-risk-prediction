
import joblib
import pandas as pd

from pathlib import Path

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


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_random_forest.pkl"

X_TEST_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "data" / "processed" / "y_test.csv"


# --------------------------------------------------
# LOAD TEST DATA AND MODEL
# --------------------------------------------------

def evaluate_holdout_model():

    model = joblib.load(MODEL_PATH)

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)["default"]

    # Remove columns excluded during model training
    X_test = X_test.drop(
        columns=["ID", "SEX", "EDUCATION", "MARRIAGE"],
        errors="ignore"
    )

    # Match the exact feature order expected by the model
    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in expected_features
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_test = X_test[expected_features]

    # --------------------------------------------------
    # GENERATE PREDICTIONS
    # --------------------------------------------------

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    # --------------------------------------------------
    # CALCULATE PERFORMANCE METRICS
    # --------------------------------------------------

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, y_pred), 4
        ),
        "precision": round(
            precision_score(
                y_test, y_pred, zero_division=0
            ), 4
        ),
        "recall": round(
            recall_score(
                y_test, y_pred, zero_division=0
            ), 4
        ),
        "f1_score": round(
            f1_score(
                y_test, y_pred, zero_division=0
            ), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_test, y_probability), 4
        ),
        "pr_auc": round(
            average_precision_score(
                y_test, y_probability
            ), 4
        )
    }

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Default", "Default"],
        zero_division=0
    )

    return {
        "status": "Available",
        "model_name": "Tuned Random Forest",
        "total_test_records": len(y_test),
        "actual_default_records": int((y_test == 1).sum()),
        "actual_non_default_records": int((y_test == 0).sum()),
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }


# --------------------------------------------------
# RUN EVALUATION
# --------------------------------------------------

if __name__ == "__main__":

    results = evaluate_holdout_model()

    print("\n========== HELD-OUT MODEL EVALUATION ==========")

    print("Model:", results["model_name"])
    print("Test Records:", results["total_test_records"])

    print("\nPerformance Metrics:")

    for name, value in results["metrics"].items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])

    print("\nClassification Report:")
    print(results["classification_report"])
