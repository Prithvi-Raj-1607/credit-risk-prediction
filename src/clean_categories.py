
import pandas as pd

file_path = "data/raw/default_of_credit_card_clients.xls"

df = pd.read_excel(
    file_path,
    engine="calamine",
    header=1
)

# Education category mapping
education_mapping = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    0: "Other / Unknown",
    4: "Other / Unknown",
    5: "Other / Unknown",
    6: "Other / Unknown"
}

# Marriage category mapping
marriage_mapping = {
    1: "Married",
    2: "Single",
    0: "Other / Unknown",
    3: "Other / Unknown"
}

# Create cleaned categorical columns
df["EDUCATION_CLEAN"] = df["EDUCATION"].map(
    education_mapping
)

df["MARRIAGE_CLEAN"] = df["MARRIAGE"].map(
    marriage_mapping
)

# Validate mappings
print("\n========== CLEANED EDUCATION ==========")
print(df["EDUCATION_CLEAN"].value_counts())

print("\n========== CLEANED MARRIAGE ==========")
print(df["MARRIAGE_CLEAN"].value_counts())

print("\n========== MISSING VALUE VALIDATION ==========")
print("Education missing:", df["EDUCATION_CLEAN"].isnull().sum())
print("Marriage missing:", df["MARRIAGE_CLEAN"].isnull().sum())

print("\nCategory cleaning completed!")
