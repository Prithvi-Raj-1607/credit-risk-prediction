
import pandas as pd

file_path = "data/raw/default_of_credit_card_clients.xls"

df = pd.read_excel(
    file_path,
    engine="calamine",
    header=1
)

repayment_columns = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

# Count months with a positive payment delay
df["DELAYED_MONTHS_COUNT"] = (
    df[repayment_columns] > 0
).sum(axis=1)

# Maximum positive payment delay
df["MAX_DELAY"] = (
    df[repayment_columns]
    .clip(lower=0)
    .max(axis=1)
)

# Average positive delay across all six months
df["AVG_DELAY"] = (
    df[repayment_columns]
    .clip(lower=0)
    .mean(axis=1)
)

print("\n========== ENGINEERED FEATURES ==========")

print(
    df[
        repayment_columns + [
            "DELAYED_MONTHS_COUNT",
            "MAX_DELAY",
            "AVG_DELAY"
        ]
    ].head(10)
)

print("\n========== FEATURE SUMMARY ==========")

print(
    df[
        [
            "DELAYED_MONTHS_COUNT",
            "MAX_DELAY",
            "AVG_DELAY"
        ]
    ].describe().round(2)
)

print("\nFeature engineering completed!")
