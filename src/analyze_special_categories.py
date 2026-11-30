import pandas as pd

file_path = "data/raw/default_of_credit_card_clients.xls"

df = pd.read_excel(
    file_path,
    engine="calamine",
    header=1
)

categorical_columns = ["EDUCATION", "MARRIAGE"]

for column in categorical_columns:

    print(f"\n========== {column} ANALYSIS ==========")

    summary = df.groupby(column)["default payment next month"].agg(
        Total_Customers="count",
        Default_Customers="sum",
        Default_Rate="mean"
    )

    summary["Default_Rate"] *= 100

    print(summary.round(2))