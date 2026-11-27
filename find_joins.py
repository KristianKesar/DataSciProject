# Kristian Kesar, C00296348
import glob
import os
import pandas as pd

# Change this to the folder your CSVs are in
FOLDER = "data"

# Load every CSV into a dictionary: {file name: dataframe}
tables = {}
for file in sorted(glob.glob(f"{FOLDER}/*.csv")):
    name = os.path.basename(file).replace(".csv", "")
    tables[name] = pd.read_csv(file)

names = list(tables)
print(f"Checking how {len(names)} files connect...\n")

# Compare every pair of files and look for columns they share
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        shared = set(tables[a].columns) & set(tables[b].columns)

        for col in shared:
            values_a = set(tables[a][col].dropna())
            values_b = set(tables[b][col].dropna())
            if not values_a:
                continue

            # What % of a's values also appear in b?
            match = len(values_a & values_b) / len(values_a) * 100
            if match == 0:
                continue

            # A column is a "key" in a file if each value appears only once
            a_unique = tables[a][col].is_unique
            b_unique = tables[b][col].is_unique
            if a_unique and b_unique:
                kind = "one-to-one"
            elif a_unique or b_unique:
                kind = "one-to-many"
            else:
                kind = "many-to-many (be careful joining)"

            print(f"{a} <-> {b} on '{col}': {match:.0f}% match, {kind}")
