
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "distilbert_fake_news"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)

tests = [
    "The government announced a new economic policy today.",
    "The central bank released its official monetary policy statement.",
    "Scientists claim that drinking water makes people invisible.",
    "A local football team won its match on Sunday.",
    "The Earth is flat and scientists are hiding the truth.",
]

print("Device:", device)
print("\n--- MODEL DIAGNOSTIC ---")

for text in tests:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    fake = probabilities[0].item() * 100
    real = probabilities[1].item() * 100

    print("\nText:", text)
    print(f"Fake score: {fake:.2f}%")
    print(f"Real score: {real:.2f}%")
    print("Predicted class:", "Fake" if fake > real else "Real")
