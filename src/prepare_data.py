import pandas as pd

# Load dataset
df = pd.read_csv("data/queue_data.csv")

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# Features we will use for prediction
features = [
    "current_queue",
    "arrival_rate",
    "service_rate",
    "active_counters",
    "avg_service_time",
    "hour",
    "day_of_week"
]

# Prediction targets
targets = [
    "queue_5min",
    "queue_10min",
    "queue_15min",
    "queue_20min"
]

print("=" * 60)
print("DATA PREPARATION CHECK")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)

print("\nFirst timestamp:")
print(df["timestamp"].iloc[0])

print("Last timestamp:")
print(df["timestamp"].iloc[-1])

print("\nFeatures:")
for feature in features:
    print(" -", feature)

print("\nTargets:")
for target in targets:
    print(" -", target)

print("\nFirst 5 timestamps AFTER sorting:")
print(df["timestamp"].head().to_string(index=False))

print("\nLast 5 timestamps:")
print(df["timestamp"].tail().to_string(index=False))