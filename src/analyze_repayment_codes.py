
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

for column in repayment_columns:

    print(f"\n========== {column} ==========")

    summary = df[column].value_counts().sort_index()

    print(summary)

    print("\nPercentage distribution:")
    print(
        (df[column].value_counts(normalize=True).sort_index() * 100)
        .round(2)
    )
