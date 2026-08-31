import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Load dataset
df = pd.read_csv("data/queue_data.csv")

# Convert timestamp and sort
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# 80/20 chronological split
split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

# Targets
targets = [
    "queue_5min",
    "queue_10min",
    "queue_15min",
    "queue_20min"
]

print("=" * 60)
print("BASELINE MODEL — CURRENT QUEUE PREDICTION")
print("=" * 60)

for target in targets:

    # Baseline: predict future queue = current queue
    actual = test[target]
    predicted = test["current_queue"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print(f"\n{target}")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")