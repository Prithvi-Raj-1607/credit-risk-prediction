
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
file_path = "data/raw/default_of_credit_card_clients.xls"
df = pd.read_excel(file_path, engine="calamine", header=1)

# Set visualization style
sns.set_theme(style="whitegrid")

# Create output directory if needed
import os
os.makedirs("reports/figures", exist_ok=True)

# 1. Default distribution
plt.figure(figsize=(7, 5))
sns.countplot(
    data=df,
    x="default payment next month"
)
plt.title("Distribution of Credit Card Defaults")
plt.xlabel("Default Next Month (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.savefig("reports/figures/default_distribution.png",
            bbox_inches="tight")
plt.show()

# 2. Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="AGE",
    bins=20,
    kde=True
)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.savefig("reports/figures/age_distribution.png",
            bbox_inches="tight")
plt.show()

# 3. Credit limit distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x="LIMIT_BAL",
    bins=30,
    kde=True
)
plt.title("Credit Limit Distribution")
plt.xlabel("Credit Limit (NT$)")
plt.ylabel("Number of Customers")
plt.savefig("reports/figures/credit_limit_distribution.png",
            bbox_inches="tight")
plt.show()

print("Visualizations generated successfully!")


# 4. AUTOMATIC VISUALIZATION INSIGHTS

print("\n========== VISUALIZATION INSIGHTS ==========")

# Default distribution
print("\n1. DEFAULT DISTRIBUTION")
print(df["default payment next month"].value_counts())
print("\nDefault Percentage:")
print(
    (df["default payment next month"].value_counts(normalize=True) * 100)
    .round(2)
)

# Age distribution
print("\n2. AGE DISTRIBUTION")
print("Average Age:", round(df["AGE"].mean(), 2))
print("Median Age:", df["AGE"].median())
print("Most Common Age:", df["AGE"].mode()[0])

# Credit limit distribution
print("\n3. CREDIT LIMIT DISTRIBUTION")
print("Average Credit Limit:", round(df["LIMIT_BAL"].mean(), 2))
print("Median Credit Limit:", df["LIMIT_BAL"].median())
print("Minimum Credit Limit:", df["LIMIT_BAL"].min())
print("Maximum Credit Limit:", df["LIMIT_BAL"].max())

# Default rate by age group
print("\n4. DEFAULT RATE BY AGE GROUP")

df["AGE_GROUP"] = pd.cut(
    df["AGE"],
    bins=[20, 30, 40, 50, 60, 80],
    labels=["21-30", "31-40", "41-50", "51-60", "61-79"]
)

print(
    df.groupby("AGE_GROUP", observed=False)["default payment next month"]
    .mean()
    .mul(100)
    .round(2)
)

print("\nAnalysis completed!")
