
import pandas as pd
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier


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

# 4. Calculate class imbalance weight
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_weight = negative_count / positive_count

print("Scale positive weight:", round(scale_weight, 3))

# 5. Build preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 6. Build XGBoost pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBClassifier(
                scale_pos_weight=scale_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1
            )
        )
    ]
)

# 7. Define hyperparameter search space
param_grid = {
    "model__n_estimators": [200, 300, 400, 500],
    "model__max_depth": [3, 4, 5, 6, 7],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 7]
}

# 8. Stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 9. Randomized search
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

# 10. Train and search
print("\nStarting XGBoost hyperparameter tuning...")

search.fit(X_train, y_train)

# 11. Display results
print("\n========== BEST XGBOOST PARAMETERS ==========")
print(search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(search.best_score_, 4))

# 12. Save best model
os.makedirs("models", exist_ok=True)

joblib.dump(
    search.best_estimator_,
    "models/best_xgboost.pkl"
)

print("\nBest XGBoost model saved successfully!")
