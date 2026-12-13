
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

print("Fake articles:", len(fake))
print("Real articles:", len(real))

model_dir = "distilbert_fake_news"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)
model.eval()

samples = [
    "Officials announced a new public transport project today.",
    "Drinking tap water makes humans invisible for two hours."
]

for text in samples:
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=256
    )
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]

    print("\nText:", text)
    print(f"Fake: {probs[0].item() * 100:.2f}%")
    print(f"Real: {probs[1].item() * 100:.2f}%")
