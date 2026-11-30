
import pandas as pd

# Load original dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

# 1. Remove customer ID
df = df.drop(columns=["ID"])

# 2. Rename target
df = df.rename(
    columns={"default payment next month": "default"}
)

# 3. Clean categorical features
education_mapping = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    0: "Other / Unknown",
    4: "Other / Unknown",
    5: "Other / Unknown",
    6: "Other / Unknown"
}

marriage_mapping = {
    1: "Married",
    2: "Single",
    0: "Other / Unknown",
    3: "Other / Unknown"
}

df["EDUCATION_CLEAN"] = df["EDUCATION"].map(education_mapping)
df["MARRIAGE_CLEAN"] = df["MARRIAGE"].map(marriage_mapping)

# 4. Engineer repayment features
repayment_columns = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

df["DELAYED_MONTHS_COUNT"] = (df[repayment_columns] > 0).sum(axis=1)

df["MAX_DELAY"] = (
    df[repayment_columns].clip(lower=0).max(axis=1)
)

df["AVG_DELAY"] = (
    df[repayment_columns].clip(lower=0).mean(axis=1)
)

# 5. Separate features and target
X = df.drop(columns=["default"])
y = df["default"]

# 6. Validate final dataset
print("\n========== FINAL PREPROCESSING ==========")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("Total columns:", df.shape[1])

print("\nMissing values:", X.isnull().sum().sum())
print("Target values:", sorted(y.unique()))

print("\nCategorical features:")
print(["EDUCATION_CLEAN", "MARRIAGE_CLEAN"])

print("\nEngineered features:")
print([
    "DELAYED_MONTHS_COUNT",
    "MAX_DELAY",
    "AVG_DELAY"
])

# 7. Save processed dataset
processed_df = X.copy()
processed_df["default"] = y

output_path = "data/processed/credit_risk_cleaned.csv"
processed_df.to_csv(output_path, index=False)

print("\nSaved processed dataset:", output_path)
print("\nPreprocessing completed successfully!")
