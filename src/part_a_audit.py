
from pathlib import Path
import pandas as pd

# Load original raw data without modifying it
df = pd.read_csv("data/orders.csv")

print("\n========== PART A: DATA QUALITY AUDIT ==========")

# 1. Dataset dimensions
print("\n1. DATASET SIZE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# 2. Missing values
print("\n2. MISSING VALUES")
missing = df.isnull().sum()
missing_report = pd.DataFrame({
    "missing_count": missing,
    "missing_percentage": (missing / len(df) * 100).round(2)
})
print(missing_report)

# 3. Duplicate records
print("\n3. DUPLICATES")
print("Exact duplicate rows:", df.duplicated().sum())
print("Duplicate order IDs:", df["order_id"].duplicated().sum())

# 4. Unique city values
print("\n4. CITY VARIATIONS")
print(df["city"].value_counts(dropna=False).to_string())

# 5. Date format examples
print("\n5. ORDER TIMESTAMP EXAMPLES")
print(df["order_ts"].head(20).to_string(index=False))

# 6. Currency format examples
print("\n6. ORDER VALUE EXAMPLES")
print(df["order_value_inr"].head(20).to_string(index=False))

# 7. Numeric column statistics
print("\n7. NUMERIC COLUMN SUMMARY")
numeric_columns = [
    "items", "distance_km", "prep_time_min",
    "rider_load", "promo_used", "delivery_time_min",
    "cancelled", "refund_issued"
]
print(df[numeric_columns].describe().to_string())

# 8. Categorical values
print("\n8. CATEGORICAL VALUES")
for column in ["weather", "payment_mode", "city"]:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False).to_string())

# 9. Target and leakage checks
print("\n9. TARGET / LEAKAGE CHECKS")
print("Cancelled distribution:")
print(df["cancelled"].value_counts(dropna=False))

print("\nRefund issued distribution:")
print(df["refund_issued"].value_counts(dropna=False))

# 10. Save audit report
Path("reports").mkdir(exist_ok=True)

with open("reports/partA_initial_audit.txt", "w", encoding="utf-8") as file:
    file.write("PART A - INITIAL DATA QUALITY AUDIT\n")
    file.write(f"Rows: {len(df)}\n")
    file.write(f"Columns: {len(df.columns)}\n")
    file.write(f"Exact duplicate rows: {df.duplicated().sum()}\n")
    file.write("\nMissing values:\n")
    file.write(missing_report.to_string())
    file.write("\n\nCity values:\n")
    file.write(df["city"].value_counts(dropna=False).to_string())
    file.write("\n\nNumeric summary:\n")
    file.write(df[numeric_columns].describe().to_string())

print("\nAudit saved to reports/partA_initial_audit.txt")
