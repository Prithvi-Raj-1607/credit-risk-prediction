
import numpy as np
import pandas as pd

from pathlib import Path
from src.database import get_prediction_features


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

BASELINE_PATH = BASE_DIR / "data" / "processed" / "X_train.csv"

EPSILON = 0.0001
MINIMUM_SAMPLE_SIZE = 100

# Repayment status codes represent categories, not continuous values.
CATEGORICAL_FEATURES = {
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
}


# --------------------------------------------------
# LOAD BASELINE DATA
# --------------------------------------------------

def load_baseline_data():
    """Load original training features."""

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Baseline dataset not found: {BASELINE_PATH}"
        )

    return pd.read_csv(BASELINE_PATH)


# --------------------------------------------------
# LOAD CURRENT PRODUCTION DATA
# --------------------------------------------------

def load_current_data(limit=500):
    """Load recent customer features from PostgreSQL."""

    records = get_prediction_features(limit=limit)

    if not records:
        return pd.DataFrame()

    feature_records = [
        record["customer_features"]
        for record in records
        if record.get("customer_features") is not None
    ]

    if not feature_records:
        return pd.DataFrame()

    return pd.DataFrame(feature_records)


# --------------------------------------------------
# NUMERICAL PSI
# --------------------------------------------------

def calculate_numerical_psi(baseline, current, bins=10):
    """Calculate PSI for a numerical feature."""

    baseline = pd.to_numeric(
        baseline, errors="coerce"
    ).dropna()

    current = pd.to_numeric(
        current, errors="coerce"
    ).dropna()

    if baseline.empty or current.empty:
        return np.nan

    breakpoints = np.unique(
        np.quantile(
            baseline,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(breakpoints) < 2:
        return np.nan

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    baseline_counts, _ = np.histogram(
        baseline, bins=breakpoints
    )

    current_counts, _ = np.histogram(
        current, bins=breakpoints
    )

    baseline_percentage = baseline_counts / len(baseline)
    current_percentage = current_counts / len(current)

    baseline_percentage = np.clip(
        baseline_percentage, EPSILON, None
    )

    current_percentage = np.clip(
        current_percentage, EPSILON, None
    )

    psi = np.sum(
        (current_percentage - baseline_percentage)
        * np.log(current_percentage / baseline_percentage)
    )

    return float(psi)


# --------------------------------------------------
# CATEGORICAL PSI
# --------------------------------------------------

def calculate_categorical_psi(baseline, current):
    """Calculate PSI for a categorical feature."""

    baseline = baseline.fillna("Missing").astype(str)
    current = current.fillna("Missing").astype(str)

    categories = sorted(
        set(baseline.unique()) |
        set(current.unique())
    )

    if not categories:
        return np.nan

    baseline_counts = (
        baseline.value_counts()
        .reindex(categories, fill_value=0)
    )

    current_counts = (
        current.value_counts()
        .reindex(categories, fill_value=0)
    )

    baseline_percentage = (
        baseline_counts / len(baseline)
    ).to_numpy()

    current_percentage = (
        current_counts / len(current)
    ).to_numpy()

    baseline_percentage = np.clip(
        baseline_percentage, EPSILON, None
    )

    current_percentage = np.clip(
        current_percentage, EPSILON, None
    )

    psi = np.sum(
        (current_percentage - baseline_percentage)
        * np.log(current_percentage / baseline_percentage)
    )

    return float(psi)


# --------------------------------------------------
# DRIFT INTERPRETATION
# --------------------------------------------------

def interpret_psi(psi):
    """Interpret PSI using commonly used heuristic thresholds."""

    if pd.isna(psi):
        return "Insufficient Variation or Invalid Data"

    if psi < 0.10:
        return "No Significant Drift"

    elif psi < 0.25:
        return "Moderate Drift"

    return "Significant Drift"


# --------------------------------------------------
# COMPLETE DRIFT ANALYSIS
# --------------------------------------------------

def detect_data_drift(baseline_df, current_df):
    """Compare feature distributions when sample size is sufficient."""

    if current_df.empty:
        raise ValueError(
            "No current customer data available."
        )

    if len(current_df) < MINIMUM_SAMPLE_SIZE:
        raise ValueError(
            f"Insufficient prediction records: {len(current_df)}. "
            f"At least {MINIMUM_SAMPLE_SIZE} records are required "
            "for preliminary drift analysis."
        )

    common_features = [
        feature
        for feature in baseline_df.columns
        if feature in current_df.columns
    ]

    if not common_features:
        raise ValueError(
            "No common features found between baseline and current data."
        )

    results = []

    for feature in common_features:

        baseline_series = baseline_df[feature]
        current_series = current_df[feature]

        if feature in CATEGORICAL_FEATURES:
            psi = calculate_categorical_psi(
                baseline_series,
                current_series
            )

        elif (
            pd.api.types.is_numeric_dtype(baseline_series)
            and pd.api.types.is_numeric_dtype(current_series)
        ):
            psi = calculate_numerical_psi(
                baseline_series,
                current_series
            )

        else:
            psi = calculate_categorical_psi(
                baseline_series,
                current_series
            )

        results.append({
            "Feature": feature,
            "PSI": round(psi, 4) if not pd.isna(psi) else np.nan,
            "Drift Status": interpret_psi(psi)
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# DRIFT SUMMARY
# --------------------------------------------------

def get_drift_summary(drift_results, sample_size):
    """Generate an overall summary of feature drift."""

    no_drift = (
        drift_results["Drift Status"] == "No Significant Drift"
    ).sum()

    moderate_drift = (
        drift_results["Drift Status"] == "Moderate Drift"
    ).sum()

    significant_drift = (
        drift_results["Drift Status"] == "Significant Drift"
    ).sum()

    insufficient = (
        drift_results["Drift Status"]
        == "Insufficient Variation or Invalid Data"
    ).sum()

    if significant_drift > 0:
        overall_status = "Significant Drift Detected"
    elif moderate_drift > 0:
        overall_status = "Moderate Drift Detected"
    elif no_drift > 0:
        overall_status = "No Significant Drift Detected"
    else:
        overall_status = "Unable to Determine Drift"

    return {
        "Overall Status": overall_status,
        "Current Prediction Records": sample_size,
        "Features Analyzed": len(drift_results),
        "No Significant Drift": int(no_drift),
        "Moderate Drift": int(moderate_drift),
        "Significant Drift": int(significant_drift),
        "Insufficient Variation / Invalid": int(insufficient)
    }


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== DATA DRIFT DETECTION ==========")

    baseline_df = load_baseline_data()
    current_df = load_current_data(limit=500)

    print("\nBaseline dataset shape:", baseline_df.shape)
    print("Current prediction dataset shape:", current_df.shape)

    if current_df.empty:

        print("\nWARNING: No customer prediction records available.")

    elif len(current_df) < MINIMUM_SAMPLE_SIZE:

        print("\n========== DRIFT ANALYSIS STATUS ==========")
        print("Status: Insufficient Data")
        print("Required records:", MINIMUM_SAMPLE_SIZE)
        print("Available records:", len(current_df))

        print(
            "\nPSI calculation skipped to prevent "
            "misleading drift results."
        )

    else:

        drift_results = detect_data_drift(
            baseline_df,
            current_df
        )

        summary = get_drift_summary(
            drift_results,
            len(current_df)
        )

        print("\n========== DRIFT SUMMARY ==========")

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\n========== FEATURE-WISE DRIFT ==========")

        print(
            drift_results.sort_values(
                "PSI",
                ascending=False,
                na_position="last"
            ).to_string(index=False)
        )
