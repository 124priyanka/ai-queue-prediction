import pandas as pd

# Load dataset
df = pd.read_csv("data/queue_data.csv")

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# Features
features = [
    "current_queue",
    "arrival_rate",
    "service_rate",
    "active_counters",
    "avg_service_time",
    "hour",
    "day_of_week"
]

# Targets
targets = [
    "queue_5min",
    "queue_10min",
    "queue_15min",
    "queue_20min"
]

# 80/20 chronological split
split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

X_train = train[features]
X_test = test[features]

y_train = train[targets]
y_test = test[targets]

print("=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

print(f"\nTotal rows: {len(df)}")
print(f"Training rows: {len(train)}")
print(f"Testing rows: {len(test)}")

print("\nTRAINING PERIOD:")
print(train["timestamp"].iloc[0])
print("to")
print(train["timestamp"].iloc[-1])

print("\nTESTING PERIOD:")
print(test["timestamp"].iloc[0])
print("to")
print(test["timestamp"].iloc[-1])

print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("\ny_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)