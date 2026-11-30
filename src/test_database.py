
from database import save_prediction

prediction_id = save_prediction(
    default_probability=26.60,
    risk_category="Low Risk",
    predicted_class=0,
    model_name="Random Forest"
)

print("Returned prediction ID:", prediction_id)
