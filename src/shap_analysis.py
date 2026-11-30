
import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# 1. Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# 2. Exclude sensitive and redundant features
X_test = X_test.drop(
    columns=["SEX", "EDUCATION", "MARRIAGE"]
)

# 3. Load tuned Random Forest model
model = joblib.load("models/best_random_forest.pkl")

# 4. Get preprocessing and trained model
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]

# 5. Transform test data
X_transformed = preprocessor.transform(X_test)

# Convert sparse matrix into a dense array
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

print("Transformed dataset shape:", X_transformed_df.shape)

# 7. Create SHAP Tree Explainer
explainer = shap.TreeExplainer(classifier)

# 8. Calculate SHAP values
# Use a sample to keep computation manageable
sample_size = min(1000, X_transformed_df.shape[0])

X_sample = X_transformed_df.sample(
    n=sample_size,
    random_state=42
)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_sample)

# 9. Handle binary classification output
if isinstance(shap_values, list):
    shap_values = shap_values[1]
elif len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

# 10. Create output folder
os.makedirs("reports/figures", exist_ok=True)

# 11. SHAP Summary Plot
plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    X_sample,
    show=False,
    max_display=15
)

plt.title("Random Forest - SHAP Summary Plot")
plt.tight_layout()

plt.savefig(
    "reports/figures/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 12. SHAP Bar Plot
plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False,
    max_display=15
)

plt.title("Random Forest - SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    "reports/figures/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSHAP analysis completed successfully!")

print("\nSaved files:")
print("1. reports/figures/shap_summary.png")
print("2. reports/figures/shap_feature_importance.png")
