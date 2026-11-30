
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_random_forest.pkl"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Load trained model
model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]


def explain_customer(customer_data):

    """
    Generate a SHAP explanation for an individual customer.

    Parameters:
        customer_data: Dictionary containing customer features.

    Returns:
        Dictionary containing probability, feature contributions
        and the generated SHAP plot path.
    """

    # Convert customer input into DataFrame
    customer = pd.DataFrame([customer_data])

    # Remove sensitive and redundant columns if present
    customer = customer.drop(
        columns=[
            "ID",
            "SEX",
            "EDUCATION",
            "MARRIAGE"
        ],
        errors="ignore"
    )

    # Ensure correct feature order
    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in expected_features
        if feature not in customer.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing customer features: {missing_features}"
        )

    customer = customer[expected_features]

    # Predict default probability
    probability = float(
        model.predict_proba(customer)[0][1]
    )

    predicted_class = int(probability >= 0.50)

    # Transform customer data
    transformed = preprocessor.transform(customer)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    customer_transformed = pd.DataFrame(
        transformed,
        columns=feature_names
    )

    # Calculate SHAP values
    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(
        customer_transformed
    )

    # Handle different SHAP output formats
    if isinstance(shap_values, list):

        customer_shap_values = shap_values[1][0]

    elif len(shap_values.shape) == 3:

        customer_shap_values = shap_values[0, :, 1]

    else:

        customer_shap_values = shap_values[0]

    # Extract expected value
    expected_value = explainer.expected_value

    if hasattr(expected_value, "__len__"):

        base_value = expected_value[1]

    else:

        base_value = expected_value

    # Create SHAP explanation
    explanation = shap.Explanation(
        values=customer_shap_values,
        base_values=base_value,
        data=customer_transformed.iloc[0].values,
        feature_names=feature_names
    )

    # Generate waterfall plot
    plot_path = FIGURES_DIR / "customer_shap_waterfall.png"

    plt.figure(figsize=(10, 8))

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title("Individual Customer - SHAP Explanation")
    plt.tight_layout()

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close("all")

    # Calculate feature contributions
    feature_contributions = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": customer_shap_values
    })

    feature_contributions["Absolute SHAP"] = (
        feature_contributions["SHAP Value"].abs()
    )

    feature_contributions = (
        feature_contributions
        .sort_values(
            by="Absolute SHAP",
            ascending=False
        )
        .head(10)
        .reset_index(drop=True)
    )

    # Return results
    return {
        "default_probability": round(probability * 100, 2),
        "predicted_class": predicted_class,
        "feature_contributions": feature_contributions,
        "plot_path": str(plot_path)
    }
