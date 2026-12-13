import pandas as pd

# Load fake news from your dataset
df = pd.read_csv("Fake.csv")

# Handle missing headline and article text
df["title"] = df["title"].fillna("").astype(str)
df["text"] = df["text"].fillna("").astype(str)

# Keep articles with a headline or article body
df = df[
    df["title"].str.strip().ne("")
    | df["text"].str.strip().ne("")
].copy()

# Select one random article
article = df.sample(n=1).iloc[0]

print("\n===== FAKE NEWS FROM YOUR DATASET =====")

print("\nHEADLINE:")
print(article["title"])

print("\nARTICLE:")
print(article["text"])

print("\n===== END OF ARTICLE =====")
print("Dataset label: Fake (label 0)")
