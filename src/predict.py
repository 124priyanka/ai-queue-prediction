import joblib
import pandas as pd
from datetime import datetime


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "rf_queue_model.joblib"

model = joblib.load(MODEL_PATH)


# Features used during training
FEATURES = [
    "current_queue",
    "arrival_rate",
    "service_rate",
    "active_counters",
    "avg_service_time",
    "hour",
    "day_of_week",
    "queue_growth_rate",
    "total_service_capacity"
]


def predict_queue(
    current_queue,
    arrival_rate,
    service_rate,
    active_counters,
    avg_service_time,
    hour,
    day_of_week
):

    # Calculate queue dynamics
    total_service_capacity = service_rate * active_counters

    queue_growth_rate = (
        arrival_rate - total_service_capacity
    )

    # Create input
    data = pd.DataFrame([{
        "current_queue": current_queue,
        "arrival_rate": arrival_rate,
        "service_rate": service_rate,
        "active_counters": active_counters,
        "avg_service_time": avg_service_time,
        "hour": hour,
        "day_of_week": day_of_week,
        "queue_growth_rate": queue_growth_rate,
        "total_service_capacity": total_service_capacity
    }])

    # Prediction
    prediction = model.predict(data)[0]

    # Make sure queue cannot be negative
    prediction = [max(0, round(x)) for x in prediction]

    return {
        "5_min": prediction[0],
        "10_min": prediction[1],
        "15_min": prediction[2],
        "20_min": prediction[3]
    }


# ==========================================
# TEST THE MODEL
# ==========================================

if __name__ == "__main__":

    result = predict_queue(
        current_queue=24,
        arrival_rate=2.5,
        service_rate=1.4,
        active_counters=3,
        avg_service_time=0.71,
        hour=14,
        day_of_week=2
    )

    print("=" * 50)
    print("AI QUEUE PREDICTION")
    print("=" * 50)

    print("\nCurrent queue: 24 people")

    print("\nPredicted queue:")

    for time, people in result.items():
        print(f"{time}: {people} people")