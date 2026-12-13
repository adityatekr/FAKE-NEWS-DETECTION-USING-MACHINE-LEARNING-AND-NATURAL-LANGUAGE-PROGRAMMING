
import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load datasets
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

# 2. Combine datasets
df = pd.concat([fake, real], ignore_index=True)
df = df.dropna(subset=["text"])
df = df.drop_duplicates(subset=["text"])

# Combine title and article text
df["title"] = df["title"].fillna("")
df["content"] = df["title"] + " " + df["text"]

# 3. Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["content"] = df["content"].apply(clean_text)

# 4. Prepare features and labels
X = df["content"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create NLP + ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 6. Train model
print("Training model...")
model.fit(X_train, y_train)

# 7. Evaluate model
predictions = model.predict(X_test)

print("\nModel Evaluation")
print("----------------")
print("Training articles:", len(X_train))
print("Testing articles:", len(X_test))
print("Accuracy:", round(
    accuracy_score(y_test, predictions) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Fake", "Real"],
    zero_division=0
))

# 8. Save trained model
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved as fake_news_model.pkl")
print("Training completed successfully!")


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import time

# Evaluate model performance
print("\n===== MODEL PERFORMANCE EVALUATION =====")

accuracy = accuracy_score(y_test, predictions)

# Label 0 = Fake News, Label 1 = Real News
# Calculate metrics for fake news specifically
precision = precision_score(
    y_test, predictions, pos_label=0, zero_division=0
)
recall = recall_score(
    y_test, predictions, pos_label=0, zero_division=0
)
f1 = f1_score(
    y_test, predictions, pos_label=0, zero_division=0
)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision (Fake News): {precision:.4f}")
print(f"Recall (Fake News):    {recall:.4f}")
print(f"F1-Score (Fake News):  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Fake News", "Real News"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_test, predictions, labels=[0, 1])
print("Confusion Matrix:")
print(cm)

# Display confusion matrix graph
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fake News", "Real News"]
)
display.plot()
plt.title("Fake News Detection - Confusion Matrix")
plt.tight_layout()
plt.show()

# Measure prediction time for one article
sample_news = X_test.iloc[0]
start = time.perf_counter()
model.predict([sample_news])
elapsed = (time.perf_counter() - start) * 1000

print(f"\nSingle article prediction time: {elapsed:.2f} ms")
