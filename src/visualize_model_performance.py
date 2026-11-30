
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_random_forest.pkl"
X_TEST_PATH = BASE_DIR / "data" / "processed" / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "data" / "processed" / "y_test.csv"

FIGURES_DIR = BASE_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MODEL AND TEST DATA
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH)["default"]

# Remove ID and sensitive/redundant columns
X_test = X_test.drop(
    columns=["ID", "SEX", "EDUCATION", "MARRIAGE"],
    errors="ignore"
)

# Match the exact feature order used during training
expected_features = list(model.feature_names_in_)

missing_features = [
    feature for feature in expected_features
    if feature not in X_test.columns
]

if missing_features:
    raise ValueError(
        f"Missing required model features: {missing_features}"
    )

X_test = X_test[expected_features]


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, probabilities)

pr_auc = average_precision_score(y_test, probabilities)


# --------------------------------------------------
# 1. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Default", "Default"],
    yticklabels=["No Default", "Default"],
    annot_kws={"size": 13}
)

plt.title("Tuned Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 2. ROC CURVE
# --------------------------------------------------

fpr, tpr, _ = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Tuned Random Forest (AUC = {roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("Tuned Random Forest - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 3. PRECISION-RECALL CURVE
# --------------------------------------------------

precision, recall, _ = precision_recall_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"Tuned Random Forest (AP = {pr_auc:.3f})"
)

plt.title("Tuned Random Forest - Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\n========== MODEL VISUALIZATIONS GENERATED ==========")

print("Model: Tuned Random Forest")
print("Test records:", len(y_test))

print("\nEvaluation Metrics:")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {pr_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nSaved Figures:")
print(FIGURES_DIR / "confusion_matrices.png")
print(FIGURES_DIR / "roc_curve.png")
print(FIGURES_DIR / "precision_recall_curve.png")

print("\nAll three visualizations generated successfully!")
