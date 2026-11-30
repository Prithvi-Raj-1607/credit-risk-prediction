
import pandas as pd

# Load dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

target = "default payment next month"

bill_columns = [
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"
]

payment_columns = [
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

# 1. Average bill amount by default status
print("\n========== BILL AMOUNT BY DEFAULT STATUS ==========")

print(
    df.groupby(target)[bill_columns]
    .mean()
    .round(2)
    .to_string()
)

# 2. Average payment amount by default status
print("\n========== PAYMENT AMOUNT BY DEFAULT STATUS ==========")

print(
    df.groupby(target)[payment_columns]
    .mean()
    .round(2)
    .to_string()
)

# 3. Average credit limit by default status
print("\n========== CREDIT LIMIT BY DEFAULT STATUS ==========")

print(
    df.groupby(target)["LIMIT_BAL"]
    .agg(["count", "mean", "median"])
    .round(2)
)

# 4. Total bills and payments per customer
df["TOTAL_BILL"] = df[bill_columns].sum(axis=1)
df["TOTAL_PAYMENT"] = df[payment_columns].sum(axis=1)

print("\n========== TOTAL FINANCIAL BEHAVIOUR ==========")

print(
    df.groupby(target)[["TOTAL_BILL", "TOTAL_PAYMENT"]]
    .mean()
    .round(2)
)

print("\nFinancial pattern analysis completed!")
