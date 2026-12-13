import pandas as pd
import re

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0  # 0 = Fake
real["label"] = 1  # 1 = Real

df = pd.concat([fake, real], ignore_index=True)
df = df[["title", "text", "label"]]
df = df.dropna(subset=["text"])
df = df.drop_duplicates(subset=["text"])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["title"] = df["title"].fillna("").apply(clean_text)
df["text"] = df["text"].apply(clean_text)
df.to_csv("cleaned_news.csv", index=False)

print("Preprocessing completed!")
print("Total articles:", len(df))
print("Label counts (0 = Fake, 1 = Real):")
print(df["label"].value_counts())
print("Saved file: cleaned_news.csv")
