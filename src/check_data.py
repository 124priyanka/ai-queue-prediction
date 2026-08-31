import pandas as pd

# Load dataset
file_path = "data/queue_data.csv"
df = pd.read_csv(file_path)

print("=" * 50)
print("QUEUE DATASET CHECK")
print("=" * 50)

# Basic information
print(f"\nRows: {len(df)}")
print(f"Columns: {len(df.columns)}")

print("\nColumn names:")
for column in df.columns:
    print("-", column)

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Duplicate rows
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# Dataset preview
print("\nFirst 5 rows:")
print(df.head())

# Data types
print("\nData types:")
print(df.dtypes)