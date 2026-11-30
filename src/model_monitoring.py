
import pandas as pd
from src.database import get_prediction_history


def get_monitoring_data(limit=500):

    """
    Retrieve prediction records from PostgreSQL
    and prepare them for model monitoring.
    """

    records = get_prediction_history(limit=limit)

    if not records:
        return None

    df = pd.DataFrame(records)

    # Convert data types
    df["default_probability"] = pd.to_numeric(
        df["default_probability"],
        errors="coerce"
    )

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["default_probability", "created_at"]
    )

    if df.empty:
        return None

    return df


def get_monitoring_summary(df):

    """Calculate overall prediction monitoring metrics."""

    total_predictions = len(df)

    average_probability = df[
        "default_probability"
    ].mean()

    high_risk_count = (
        df["risk_category"] == "High Risk"
    ).sum()

    medium_risk_count = (
        df["risk_category"] == "Medium Risk"
    ).sum()

    low_risk_count = (
        df["risk_category"] == "Low Risk"
    ).sum()

    high_risk_percentage = (
        high_risk_count / total_predictions
    ) * 100

    return {
        "total_predictions": total_predictions,
        "average_probability": round(average_probability, 2),
        "high_risk_count": int(high_risk_count),
        "medium_risk_count": int(medium_risk_count),
        "low_risk_count": int(low_risk_count),
        "high_risk_percentage": round(
            high_risk_percentage, 2
        )
    }


def get_risk_distribution(df):

    """Calculate the number of predictions in each risk category."""

    distribution = (
        df["risk_category"]
        .value_counts()
        .reindex(
            ["Low Risk", "Medium Risk", "High Risk"],
            fill_value=0
        )
    )

    return pd.DataFrame({
        "Risk Category": distribution.index,
        "Number of Predictions": distribution.values
    })


def get_prediction_trend(df):

    """Calculate daily prediction trends."""

    trend = df.copy()

    trend["Date"] = (
        trend["created_at"].dt.date
    )

    daily_trend = (
        trend.groupby("Date")
        .agg(
            Total_Predictions=("prediction_id", "count"),
            Average_Default_Probability=(
                "default_probability", "mean"
            )
        )
        .reset_index()
    )

    daily_trend["Average_Default_Probability"] = (
        daily_trend["Average_Default_Probability"].round(2)
    )

    return daily_trend


if __name__ == "__main__":

    print("========== MODEL MONITORING ==========")

    df = get_monitoring_data()

    if df is None:

        print("No prediction records available.")

    else:

        summary = get_monitoring_summary(df)

        print("\nPrediction Summary:")

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\nRisk Distribution:")

        print(
            get_risk_distribution(df).to_string(index=False)
        )

        print("\nDaily Prediction Trend:")

        print(
            get_prediction_trend(df).to_string(index=False)
        )
