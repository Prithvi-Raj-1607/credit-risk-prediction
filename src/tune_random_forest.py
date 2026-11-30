
import pandas as pd
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score


# 1. Load training data
X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

# 2. Exclude sensitive and redundant features
X_train = X_train.drop(
    columns=["SEX", "EDUCATION", "MARRIAGE"]
)

# 3. Define feature groups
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

numerical_features = [
    column for column in X_train.columns
    if column not in categorical_features
]

# 4. Build preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 5. Build Random Forest pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# 6. Define hyperparameter search space
param_grid = {
    "model__n_estimators": [200, 300, 400, 500],
    "model__max_depth": [8, 10, 12, 15, 20, None],
    "model__min_samples_split": [5, 10, 15, 20],
    "model__min_samples_leaf": [2, 4, 6, 8],
    "model__max_features": ["sqrt", "log2"]
}

# 7. Stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 8. Randomized search
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=20,
    scoring="f1",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1,
    refit=True
)

# 9. Train and search
print("\nStarting Random Forest hyperparameter tuning...")

search.fit(X_train, y_train)

# 10. Display results
print("\n========== BEST RANDOM FOREST PARAMETERS ==========")
print(search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(search.best_score_, 4))

print("\nRandom Forest tuning completed!")

# Save best model
os.makedirs("models", exist_ok=True)

joblib.dump(
    search.best_estimator_,
    "models/best_random_forest.pkl"
)

print("\nBest Random Forest model saved successfully!")