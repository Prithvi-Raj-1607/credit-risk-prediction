
import pandas as pd

# Load dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

target = "default payment next month"

repayment_columns = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

print("\n========== DEFAULT RATE ACROSS SIX MONTHS ==========")

for column in repayment_columns:

    result = (
        df.groupby(column)[target]
        .agg(["count", "mean"])
    )

    result["default_rate"] = (result["mean"] * 100).round(2)

    print(f"\n{column}")
    print(result[["count", "default_rate"]].to_string())

# Overall delayed-payment frequency
print("\n========== DELAYED PAYMENT FREQUENCY ==========")

for column in repayment_columns:

    delayed = (df[column] > 0).sum()

    percentage = delayed / len(df) * 100

    print(
        f"{column}: {delayed} customers "
        f"({percentage:.2f}%) had a positive delay status"
    )
