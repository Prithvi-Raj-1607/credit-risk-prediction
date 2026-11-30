
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Load training features only
X_train = pd.read_csv("data/processed/X_train.csv")

# Exclude sensitive demographic feature from primary model
X_train = X_train.drop(columns=["SEX"])

# Identify feature groups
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

excluded_features = categorical_features + [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

numerical_features = [
    column for column in X_train.columns
    if column not in excluded_features
]

# Numerical preprocessing
numerical_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing
categorical_pipeline = Pipeline(
    steps=[
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

print("\n========== PREPROCESSING PIPELINE ==========")
print("Original training shape:", X_train.shape)
print("Transformed training shape:", X_train_processed.shape)

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

print("\nPreprocessing pipeline created successfully!")
