
import pandas as pd

# Load dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

target = "default payment next month"

# Exclude customer ID
df = df.drop(columns=["ID"])

# Calculate correlation matrix
correlation_matrix = df.corr()

# Correlation with target
print("\n========== CORRELATION WITH DEFAULT ==========")

target_correlation = (
    correlation_matrix[target]
    .drop(target)
    .sort_values(key=abs, ascending=False)
)

print(target_correlation.round(4).to_string())

# Strongly correlated feature pairs
print("\n========== HIGHLY CORRELATED FEATURE PAIRS ==========")

upper_triangle = correlation_matrix.abs().where(
    pd.DataFrame(
        True,
        index=correlation_matrix.index,
        columns=correlation_matrix.columns
    ).where(
        ~pd.DataFrame(
            False,
            index=correlation_matrix.index,
            columns=correlation_matrix.columns
        )
    )
)

# Use upper triangle to avoid duplicate pairs
import numpy as np

upper_triangle = correlation_matrix.abs().where(
    np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
)

for column in upper_triangle.columns:
    for index in upper_triangle.index:
        value = upper_triangle.loc[index, column]

        if pd.notna(value) and value > 0.70:
            print(f"{index} <-> {column}: {value:.3f}")

print("\nCorrelation analysis completed!")
