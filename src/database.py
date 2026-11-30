
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


# Load environment variables from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from the .env file")


# Create SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)


def test_connection():
    """Check whether PostgreSQL is reachable."""
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return True


def save_prediction(
    default_probability,
    risk_category,
    predicted_class,
    customer_features=None,
    model_name="Random Forest"
):
    """Save prediction results and customer features to PostgreSQL."""

    query = text("""
        INSERT INTO prediction_history (
            default_probability,
            risk_category,
            predicted_class,
            model_name,
            customer_features
        )
        VALUES (
            :default_probability,
            :risk_category,
            :predicted_class,
            :model_name,
            CAST(:customer_features AS JSONB)
        )
        RETURNING prediction_id
    """)

    features_json = (
        json.dumps(customer_features)
        if customer_features is not None
        else None
    )

    with engine.begin() as connection:
        result = connection.execute(
            query,
            {
                "default_probability": default_probability,
                "risk_category": risk_category,
                "predicted_class": predicted_class,
                "model_name": model_name,
                "customer_features": features_json
            }
        )

        prediction_id = result.scalar_one()

    print(f"Prediction saved successfully! ID: {prediction_id}")

    return prediction_id


def get_prediction_history(limit=100):
    """Retrieve recent prediction records from PostgreSQL."""

    query = text("""
        SELECT
            prediction_id,
            default_probability,
            risk_category,
            predicted_class,
            model_name,
            created_at
        FROM prediction_history
        ORDER BY created_at DESC
        LIMIT :limit
    """)

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {"limit": limit}
        )

        records = result.mappings().all()

    return [dict(record) for record in records]


def get_prediction_features(limit=500):
    """Retrieve customer input features for drift monitoring."""

    query = text("""
        SELECT
            prediction_id,
            customer_features,
            created_at
        FROM prediction_history
        WHERE customer_features IS NOT NULL
        ORDER BY created_at DESC
        LIMIT :limit
    """)

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {"limit": limit}
        )

        records = result.mappings().all()

    return [dict(record) for record in records]


def update_actual_outcome(prediction_id, actual_default):
    """Update the actual outcome for a recorded prediction."""

    if actual_default not in (0, 1):
        raise ValueError("actual_default must be 0 or 1.")

    query = text("""
        UPDATE prediction_history
        SET actual_default = :actual_default
        WHERE prediction_id = :prediction_id
        RETURNING prediction_id
    """)

    with engine.begin() as connection:
        result = connection.execute(
            query,
            {
                "prediction_id": prediction_id,
                "actual_default": actual_default
            }
        )

        updated_id = result.scalar_one_or_none()

    if updated_id is None:
        raise ValueError(
            f"Prediction ID {prediction_id} was not found."
        )

    return updated_id


def get_labeled_predictions(limit=1000):
    """Retrieve predictions with known actual outcomes."""

    query = text("""
        SELECT
            prediction_id,
            default_probability,
            predicted_class,
            actual_default,
            model_name,
            created_at
        FROM prediction_history
        WHERE actual_default IS NOT NULL
        ORDER BY created_at DESC
        LIMIT :limit
    """)

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {"limit": limit}
        )

        records = result.mappings().all()

    return [dict(record) for record in records]

def update_actual_outcome(prediction_id, actual_default):
    """Update the actual outcome for a recorded prediction."""

    if actual_default not in (0, 1):
        raise ValueError("actual_default must be 0 or 1.")

    query = text("""
        UPDATE prediction_history
        SET actual_default = :actual_default
        WHERE prediction_id = :prediction_id
        RETURNING prediction_id
    """)

    with engine.begin() as connection:
        result = connection.execute(
            query,
            {
                "prediction_id": prediction_id,
                "actual_default": actual_default
            }
        )

        updated_id = result.scalar_one_or_none()

    if updated_id is None:
        raise ValueError(
            f"Prediction ID {prediction_id} was not found."
        )

    return updated_id


def get_labeled_predictions(limit=1000):
    """Retrieve predictions with known actual outcomes."""

    query = text("""
        SELECT
            prediction_id,
            default_probability,
            predicted_class,
            actual_default,
            model_name,
            created_at
        FROM prediction_history
        WHERE actual_default IS NOT NULL
        ORDER BY created_at DESC
        LIMIT :limit
    """)

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {"limit": limit}
        )

        records = result.mappings().all()

    return [dict(record) for record in records]


if __name__ == "__main__":
    if test_connection():
        print("PostgreSQL connection successful!")
