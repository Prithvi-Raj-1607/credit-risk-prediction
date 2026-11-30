
import pandas as pd

# Load the original dataset
file_path = "data/raw/default_of_credit_card_clients.xls"

df = pd.read_excel(file_path, engine="calamine", header=1)

# 1. Dataset dimensions
print("\n========== DATASET OVERVIEW ==========")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# 2. Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 3. First five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 4. Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# 7. Target variable distribution
target_column = df.columns[-1]

print("\n========== TARGET DISTRIBUTION ==========")
print("Target Column:", target_column)
print(df[target_column].value_counts())
print("\nTarget Percentage:")
print(df[target_column].value_counts(normalize=True) * 100)
