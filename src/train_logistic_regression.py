
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# Load training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

# Exclude sensitive demographic feature
X_train = X_train.drop(columns=["SEX"])

# Identify categorical features
categorical_features = [
    "EDUCATION_CLEAN",
    "MARRIAGE_CLEAN",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

# Identify numerical features
excluded_features = categorical_features + [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

numerical_features = [
    column for column in X_train.columns
    if column not in excluded_features
]

# Build preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# Build complete ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)

# Train model
print("\nTraining Logistic Regression...")
model.fit(X_train, y_train)

# Training predictions
y_train_pred = model.predict(X_train)
y_train_prob = model.predict_proba(X_train)[:, 1]

# Evaluate training performance
print("\n========== LOGISTIC REGRESSION TRAINING RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_train, y_train_pred), 4))
print("Precision:", round(precision_score(y_train, y_train_pred), 4))
print("Recall:", round(recall_score(y_train, y_train_pred), 4))
print("F1 Score:", round(f1_score(y_train, y_train_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_train, y_train_prob), 4))

print("\nClassification Report:")
print(classification_report(y_train, y_train_pred))

print("\nLogistic Regression training completed!")
