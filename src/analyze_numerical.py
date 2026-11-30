
import pandas as pd

# Load dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

# Exclude customer ID and target
features = df.drop(
    columns=["ID", "default payment next month"]
)

# 1. Statistical summary
print("\n========== NUMERICAL SUMMARY ==========")
print(features.describe().round(2).to_string())

# 2. Minimum and maximum values
print("\n========== MINIMUM AND MAXIMUM ==========")

for column in features.columns:
    print(
        f"{column}: "
        f"Min = {features[column].min()}, "
        f"Max = {features[column].max()}"
    )
