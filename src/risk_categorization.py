
def categorize_risk(probability):

    if probability < 0 or probability > 1:
        raise ValueError(
            "Probability must be between 0 and 1."
        )

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


def get_risk_assessment(probability):

    category = categorize_risk(probability)

    return {
        "default_probability": round(probability * 100, 2),
        "risk_category": category
    }


# Test the categorization system
if __name__ == "__main__":

    test_probabilities = [
        0.15,
        0.266,
        0.45,
        0.65,
        0.85
    ]

    print("\n========== RISK CATEGORIZATION ==========")

    for probability in test_probabilities:

        assessment = get_risk_assessment(probability)

        print(
            f"Default Probability: "
            f"{assessment['default_probability']}% "
            f"| Risk: {assessment['risk_category']}"
        )
