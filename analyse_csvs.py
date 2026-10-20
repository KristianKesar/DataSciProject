import glob
import pandas as pd

# Change this to the folder your CSVs are in
FOLDER = "by_season"

files = sorted(glob.glob(f"{FOLDER}/*.csv"))
print(f"Found {len(files)} CSV files\n")

for file in files:
    df = pd.read_csv(file)

    print("=" * 60)
    print(file)
    print("=" * 60)
    print(f"Rows: {len(df)}   Columns: {len(df.columns)}")
    print(f"Duplicate rows: {df.duplicated().sum()}\n")

    print("Columns, types and missing values:")
    print(pd.DataFrame({
        "type": df.dtypes,
        "missing": df.isna().sum(),
    }))

    print("\nFirst 5 rows:")
    print(df.head())
    print("\n")
