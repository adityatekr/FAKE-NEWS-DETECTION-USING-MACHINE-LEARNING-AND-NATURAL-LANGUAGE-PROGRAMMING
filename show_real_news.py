
import pandas as pd

# Load real news from your dataset
df = pd.read_csv("True.csv")

# Select one actual article from the file
article = df.sample(n=1).iloc[0]

print("\n===== REAL NEWS FROM YOUR DATASET =====")
print("\nTITLE:")
print(article["title"])

print("\nARTICLE:")
print(article["text"])
import re
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "distilbert_fake_news"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Load a real article from the dataset.
df = pd.read_csv("True.csv")
df["title"] = df["title"].fillna("").astype(str)
df["text"] = df["text"].fillna("").astype(str)

df = df[
    df["title"].str.strip().ne("")
    | df["text"].str.strip().ne("")
].copy()

article = df.sample(n=1).iloc[0]

print("\n===== REAL NEWS FROM YOUR DATASET =====")
print("\nTITLE:")
print(article["title"])

print("\nARTICLE:")
print(article["text"])

# Load the trained model.
print("\n===== TESTING SAVED DISTILBERT MODEL =====")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()

# Test the full headline + article.
content = clean_text(
    article["title"] + " " + article["text"]
)

inputs = tokenizer(
    content,
    return_tensors="pt",
    truncation=True,
    max_length=256,
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

with torch.no_grad():
    logits = model(**inputs).logits
    scores = torch.softmax(logits, dim=-1)[0]

prediction_id = int(torch.argmax(scores).item())
prediction = model.config.id2label[prediction_id]

print("\nActual dataset label: Real")
print("Model prediction:", prediction)
print(f"Fake score: {scores[0].item() * 100:.2f}%")
print(f"Real score: {scores[1].item() * 100:.2f}%")

if prediction_id == 1:
    print("Dataset comparison: Correct label")
else:
    print("Dataset comparison: INCORRECT label")

print("\nNote: True.csv supplies the expected label for this test.")
print("This does not independently verify the article's truth.")
