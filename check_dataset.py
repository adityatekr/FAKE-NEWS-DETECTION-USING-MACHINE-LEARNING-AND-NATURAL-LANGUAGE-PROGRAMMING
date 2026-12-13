
import pandas as pd

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

print("FAKE DATASET")
print("Rows:", len(fake))
print("Columns:", fake.columns.tolist())
print("\nSample fake headlines:")
print(fake["title"].head(5).to_string(index=False))

print("\n" + "=" * 50)

print("REAL DATASET")
print("Rows:", len(real))
print("Columns:", real.columns.tolist())
print("\nSample real headlines:")
print(real["title"].head(5).to_string(index=False))

print("\n" + "=" * 50)

for name, df in [("Fake", fake), ("Real", real)]:
    print(f"\n{name} dataset:")
    print("Missing article text:", df["text"].isna().sum())
    print("Empty article text:",
          df["text"].fillna("").str.strip().eq("").sum())
    print("Average article length:",
          round(df["text"].fillna("").str.len().mean(), 1))
