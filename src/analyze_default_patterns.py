
import pandas as pd

# Load dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

target = "default payment next month"

# 1. Default rate by most recent repayment status
print("\n========== DEFAULT RATE BY REPAYMENT STATUS ==========")

print(
    df.groupby("PAY_0")[target]
    .agg(["count", "mean"])
    .assign(default_rate=lambda x: (x["mean"] * 100).round(2))
    .drop(columns="mean")
)

# 2. Default rate by credit limit groups
print("\n========== DEFAULT RATE BY CREDIT LIMIT ==========")

df["CREDIT_LIMIT_GROUP"] = pd.cut(
    df["LIMIT_BAL"],
    bins=[0, 50000, 100000, 200000, 300000, 500000, 1000001],
    labels=["0-50K", "50K-100K", "100K-200K",
            "200K-300K", "300K-500K", "500K+"]
)

print(
    df.groupby("CREDIT_LIMIT_GROUP", observed=False)[target]
    .agg(["count", "mean"])
    .assign(default_rate=lambda x: (x["mean"] * 100).round(2))
    .drop(columns="mean")
)

# 3. Default rate by education
print("\n========== DEFAULT RATE BY EDUCATION ==========")

print(
    df.groupby("EDUCATION")[target]
    .agg(["count", "mean"])
    .assign(default_rate=lambda x: (x["mean"] * 100).round(2))
    .drop(columns="mean")
)

# 4. Default rate by marriage
print("\n========== DEFAULT RATE BY MARRIAGE ==========")

print(
    df.groupby("MARRIAGE")[target]
    .agg(["count", "mean"])
    .assign(default_rate=lambda x: (x["mean"] * 100).round(2))
    .drop(columns="mean")
)
