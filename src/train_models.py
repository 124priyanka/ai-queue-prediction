import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/queue_data.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Always sort by time
df = df.sort_values("timestamp").reset_index(drop=True)


# ==========================================
# 2. FEATURES
# ==========================================

features = [
    "current_queue",
    "arrival_rate",
    "service_rate",
    "active_counters",
    "avg_service_time",
    "hour",
    "day_of_week",

    # Queue dynamics
    "queue_growth_rate",
    "total_service_capacity"
]


# ==========================================
# 3. TARGETS
# ==========================================

targets = [
    "queue_5min",
    "queue_10min",
    "queue_15min",
    "queue_20min"
]


# ==========================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================

split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

X_train = train[features]
X_test = test[features]

y_train = train[targets]
y_test = test[targets]


print("=" * 60)
print("QUEUE PREDICTION MODEL")
print("=" * 60)

print("\nTraining rows:", len(train))
print("Testing rows :", len(test))

print("\nFeatures used:")
for feature in features:
    print(" -", feature)


# ==========================================
# 5. RANDOM FOREST
# ==========================================

print("\n" + "=" * 60)
print("RANDOM FOREST")
print("=" * 60)

rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)
# Save trained Random Forest model
joblib.dump(rf_model, "rf_queue_model.joblib")

print("\nRandom Forest model saved successfully!")


# ==========================================
# 6. XGBOOST
# ==========================================

print("\n" + "=" * 60)
print("XGBOOST")
print("=" * 60)

xgb_base = XGBRegressor(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

xgb_model = MultiOutputRegressor(xgb_base)

xgb_model.fit(X_train, y_train)

xgb_predictions = xgb_model.predict(X_test)


# ==========================================
# 7. EVALUATION
# ==========================================

def evaluate(name, predictions):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    maes = []

    for i, target in enumerate(targets):

        actual = y_test[target].values
        predicted = predictions[:, i]

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        maes.append(mae)

        print(f"\n{target}")
        print(f"MAE : {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")

    print("\nAverage MAE :", f"{np.mean(maes):.2f}")


# ==========================================
# 8. RESULTS
# ==========================================

evaluate("RANDOM FOREST RESULTS", rf_predictions)

evaluate("XGBOOST RESULTS", xgb_predictions)


# ==========================================
# 9. BASELINE
# ==========================================

print("\n" + "=" * 60)
print("BASELINE")
print("=" * 60)

baseline_maes = []

for target in targets:

    actual = y_test[target].values
    predicted = test["current_queue"].values

    mae = mean_absolute_error(actual, predicted)

    baseline_maes.append(mae)

    print(f"{target}: MAE = {mae:.2f}")

print("\nAverage Baseline MAE:",
      f"{np.mean(baseline_maes):.2f}")


# ==========================================
# 10. SAMPLE PREDICTION
# ==========================================

print("\n" + "=" * 60)
print("SAMPLE PREDICTION")
print("=" * 60)

sample = X_test.iloc[[0]]

print("\nCurrent conditions:")

for feature in features:
    print(f"{feature}: {sample.iloc[0][feature]}")

prediction = xgb_model.predict(sample)[0]

print("\nXGBoost prediction:")

for target, value in zip(targets, prediction):
    print(f"{target}: {max(0, round(value))} people")