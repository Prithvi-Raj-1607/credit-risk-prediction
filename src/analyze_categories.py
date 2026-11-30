
import pandas as pd

file_path = "data/raw/default_of_credit_card_clients.xls"

df = pd.read_excel(file_path, engine="calamine", header=1)

# Categorical columns
categorical_columns = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

print("\n========== CUSTOMER CATEGORY VALUES ==========")

for column in categorical_columns:
    print(f"\n{column}")
    print(df[column].value_counts().sort_index())

# Repayment history columns
repayment_columns = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

print("\n========== REPAYMENT STATUS VALUES ==========")

for column in repayment_columns:
    print(f"\n{column}")
    print(df[column].value_counts().sort_index())
