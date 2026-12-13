
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")

csv_files = [
    "restaurants.csv",
    "customers.csv",
    "orders.csv",
    "anomaly_truth.csv",
    "interactions.csv",
    "tickets.csv",
]

for filename in csv_files:
    path = DATA_DIR / filename

    print("\n" + "=" * 70)
    print(f"FILE: {filename}")
    print("=" * 70)

    df = pd.read_csv(path)

    print("\nShape (rows, columns):")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nFirst 5 records:")
    print(df.head().to_string(index=False))

