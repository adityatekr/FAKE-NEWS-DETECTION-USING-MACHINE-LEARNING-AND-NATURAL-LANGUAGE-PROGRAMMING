
import pickle
import re

# Load trained model
with open("fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

print("FAKE NEWS DETECTION SYSTEM")
print("Enter 'exit' to stop.\n")

while True:
    title = input("Enter news title: ")

    if title.lower() == "exit":
        break

    article = input("Enter news article: ")
    news = clean_text(title + " " + article)

    prediction = model.predict([news])[0]
    probabilities = model.predict_proba([news])[0]
    confidence = max(probabilities) * 100

    if prediction == 0:
        print("Prediction: FAKE NEWS")
    else:
        print("Prediction: REAL NEWS")

    print("Model confidence: {:.2f}%".format(confidence))
    print("-" * 35)
