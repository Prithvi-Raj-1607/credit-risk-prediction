
import pandas as pd

from sklearn.model_selection import train_test_split

# Load preprocessed dataset
df = pd.read_csv("data/processed/credit_risk_cleaned.csv")

# Separate features and target
X = df.drop(columns=["default"])
y = df["default"]

# Stratified 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset shapes
print("\n========== DATASET SPLIT ==========")

print("Original dataset:", X.shape)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# Check target distribution
print("\n========== TRAINING TARGET DISTRIBUTION ==========")
print(y_train.value_counts())
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\n========== TESTING TARGET DISTRIBUTION ==========")
print(y_test.value_counts())
print((y_test.value_counts(normalize=True) * 100).round(2))

# Save split datasets
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("\nTraining and testing datasets saved successfully!")
