
import os
import sys
import joblib
import pandas as pd

# Allow imports from the src directory
sys.path.insert(
    0,
    os.path.dirname(os.path.abspath(__file__))
)

from risk_categorization import get_risk_assessment
from database import save_prediction


# Load the trained model
MODEL_PATH = "models/best_random_forest.pkl"

model = joblib.load(MODEL_PATH)


def predict_customer(customer_data):

    """
    Predict the probability of default for a customer
    and store the input features and prediction in PostgreSQL.
    """

    # Convert dictionary into DataFrame
    if isinstance(customer_data, dict):
        customer_df = pd.DataFrame([customer_data])

    elif isinstance(customer_data, pd.DataFrame):
        customer_df = customer_data.copy()

    else:
        raise TypeError(
            "Input must be a dictionary or pandas DataFrame."
        )

    if len(customer_df) != 1:
        raise ValueError(
            "Provide exactly one customer per prediction."
        )

    # Remove columns excluded from model training
    customer_df = customer_df.drop(
        columns=["ID", "SEX", "EDUCATION", "MARRIAGE"],
        errors="ignore"
    )

    # Validate expected input features
    expected_features = model.named_steps[
        "preprocessor"
    ].feature_names_in_

    missing_features = [
        feature for feature in expected_features
        if feature not in customer_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Keep features in the expected order
    customer_df = customer_df[list(expected_features)]

    # Convert the original input features into a JSON-safe dictionary
    customer_features = customer_df.iloc[0].to_dict()

    customer_features = {
        key: (
            value.item()
            if hasattr(value, "item")
            else value
        )
        for key, value in customer_features.items()
    }

    # Predict probability
    probability = model.predict_proba(customer_df)[0][1]

    # Categorize risk
    assessment = get_risk_assessment(probability)

    predicted_class = int(probability >= 0.50)

    # Save prediction and customer input features to PostgreSQL
    prediction_id = save_prediction(
        default_probability=float(
            assessment["default_probability"]
        ),
        risk_category=assessment["risk_category"],
        predicted_class=predicted_class,
        customer_features=customer_features,
        model_name="Random Forest"
    )

    return {
        "default_probability": float(
            assessment["default_probability"]
        ),
        "risk_category": assessment["risk_category"],
        "predicted_class": predicted_class,
        "prediction_id": prediction_id
    }


# Test prediction module
if __name__ == "__main__":

    test_data = pd.read_csv(
        "data/processed/X_test.csv"
    )

    # Select one sample customer
    customer = test_data.iloc[0].to_dict()

    result = predict_customer(customer)

    print("\n========== CUSTOMER PREDICTION ==========")

    for key, value in result.items():
        print(f"{key}: {value}")
