
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "reports" / "fairness_metrics.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load fairness results
df = pd.read_csv(INPUT_PATH)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "False Positive Rate",
    "False Negative Rate",
    "Prediction Rate"
]

# Generate one chart for each metric
for metric in metrics:

    plt.figure(figsize=(8, 5))

    plt.bar(df["Group"], df[metric])

    plt.title(f"{metric} Comparison Across Groups")
    plt.xlabel("Sensitive Attribute Group")
    plt.ylabel(metric)

    plt.ylim(0, 1)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    filename = metric.lower().replace(" ", "_") + "_fairness.png"
    save_path = OUTPUT_DIR / filename

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved: {save_path}")

print("\nAll fairness charts generated successfully!")
