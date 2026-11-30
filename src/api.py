
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from predict import predict_customer
from database import (
    test_connection,
    get_prediction_history,
    update_actual_outcome
)

# Initialize FastAPI application
app = FastAPI(
    title="Credit Risk Prediction API",
    description="API for predicting credit card default risk.",
    version="1.0.0"
)


# Customer input validation
class CustomerInput(BaseModel):

    LIMIT_BAL: float = Field(gt=0)
    AGE: int = Field(ge=18, le=100)

    PAY_0: int
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int

    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float

    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float

    EDUCATION_CLEAN: Literal[
        "Graduate School",
        "University",
        "High School",
        "Other / Unknown"
    ]

    MARRIAGE_CLEAN: Literal[
        "Married",
        "Single",
        "Other / Unknown"
    ]

    DELAYED_MONTHS_COUNT: int = Field(ge=0, le=6)
    MAX_DELAY: float = Field(ge=0)
    AVG_DELAY: float = Field(ge=0)


# Actual outcome input validation
class ActualOutcomeInput(BaseModel):
    actual_default: Literal[0, 1]


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Credit Risk Prediction API is running",
        "version": "1.0.0"
    }


# Health endpoint
@app.get("/health")
def health():
    try:
        test_connection()

        return {
            "status": "healthy",
            "database": "connected",
            "model": "loaded"
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Service unavailable: database connection failed."
        )


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerInput):

    try:
        customer_data = customer.model_dump()
        result = predict_customer(customer_data)

        if result.get("prediction_id") is None:
            raise HTTPException(
                status_code=503,
                detail="Prediction generated, but saving it to the database failed."
            )

        return result

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the prediction."
        )


# Prediction history endpoint
@app.get("/history")
def prediction_history(limit: int = 100):

    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 500."
        )

    try:
        records = get_prediction_history(limit)

        return {
            "total_records": len(records),
            "predictions": records
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history."
        )


# Actual outcome recording endpoint
@app.put("/predictions/{prediction_id}/actual-outcome")
def record_actual_outcome(
    prediction_id: int,
    outcome: ActualOutcomeInput
):

    if prediction_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Prediction ID must be a positive integer."
        )

    try:
        updated_id = update_actual_outcome(
            prediction_id=prediction_id,
            actual_default=outcome.actual_default
        )

        return {
            "message": "Actual outcome recorded successfully.",
            "prediction_id": updated_id,
            "actual_default": outcome.actual_default
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to record actual outcome."
        )
