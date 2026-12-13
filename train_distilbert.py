
import re
import time
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from torch.utils.data import Dataset


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_NAME = "distilbert/distilbert-base-uncased"
OUTPUT_DIR = "distilbert_fake_news"

MAX_LENGTH = 256
EPOCHS = 2
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print("PyTorch version:", torch.__version__)

if torch.cuda.is_available():
    print("Available device: CUDA")
elif (
    hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
):
    print("Available device: Apple Silicon MPS")
else:
    print("Available device: CPU")


# ==================================================
# 2. LOAD DATASETS
# ==================================================

print("\nLoading datasets...")

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

required_columns = {"text", "title"}

for name, data in [("Fake.csv", fake), ("True.csv", real)]:
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real], ignore_index=True)

df["title"] = df["title"].fillna("").astype(str)
df["text"] = df["text"].fillna("").astype(str)

# Keep records with either a headline or article text.
df = df[
    df["title"].str.strip().ne("")
    | df["text"].str.strip().ne("")
].copy()

# Count records that have a headline but no article body.
empty_body = df["text"].str.strip().eq("")
print("Records with empty article body:", empty_body.sum())

# Combine headline and body.
df["content"] = (
    df["title"].str.strip()
    + " "
    + df["text"].str.strip()
).str.strip()

# Train on headline + article, matching the intended
# input format of the prediction application.
df["content"] = (
    df["title"].str.strip()
    + " "
    + df["text"].str.strip()
).str.strip()


# ==================================================
# 3. CLEAN TEXT AND REMOVE EXACT DUPLICATES
# ==================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["content"] = df["content"].apply(clean_text)

df = df[df["content"].str.len() > 0].copy()

before = len(df)

df = df.drop_duplicates(
    subset=["content"]
).reset_index(drop=True)

print("Exact duplicate rows removed:", before - len(df))
print("Total unique articles:", len(df))

print("\nClass distribution:")
print(
    df["label"]
    .map({0: "Fake", 1: "Real"})
    .value_counts()
)

if df["label"].nunique() != 2:
    raise ValueError(
        "Both fake and real examples are required."
    )


# ==================================================
# 4. SPLIT DATA: TRAIN / VALIDATION / TEST
# ==================================================

# 70% training, 15% validation, 15% final test.
# The test set is not used for epoch-by-epoch evaluation.

train_val_df, test_df = train_test_split(
    df,
    test_size=0.15,
    random_state=SEED,
    stratify=df["label"],
)

train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.1764705882,
    random_state=SEED,
    stratify=train_val_df["label"],
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nDataset split:")
print(f"Training articles:   {len(train_df)}")
print(f"Validation articles: {len(val_df)}")
print(f"Test articles:       {len(test_df)}")

print("\nTraining label counts:")
print(train_df["label"].value_counts().sort_index())

print("\nValidation label counts:")
print(val_df["label"].value_counts().sort_index())

print("\nTest label counts:")
print(test_df["label"].value_counts().sort_index())


# ==================================================
# 5. LOAD TOKENIZER
# ==================================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ==================================================
# 6. CREATE PYTORCH DATASET
# ==================================================

class NewsDataset(Dataset):
    def __init__(self, dataframe, tokenizer):
        self.texts = dataframe["content"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=MAX_LENGTH,
        )

        encoded["labels"] = self.labels[idx]
        return encoded


train_dataset = NewsDataset(train_df, tokenizer)
val_dataset = NewsDataset(val_df, tokenizer)
test_dataset = NewsDataset(test_df, tokenizer)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ==================================================
# 7. LOAD PRETRAINED CLASSIFICATION MODEL
# ==================================================

print("\nLoading pretrained DistilBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "Fake",
        1: "Real",
    },
    label2id={
        "Fake": 0,
        "Real": 1,
    },
)

print("Label mapping:", model.config.id2label)


# ==================================================
# 8. TRAINING SETTINGS
# ==================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    weight_decay=0.01,

    # Validation set only during training.
    eval_strategy="epoch",

    # Avoid saving a full checkpoint every epoch.
    save_strategy="no",

    logging_steps=100,
    report_to="none",
    dataloader_num_workers=0,

    # Let Transformers select an available accelerator,
    # including MPS on supported Apple Silicon systems.
    use_cpu=False,

    seed=SEED,
)

print("\nTrainer will select the available supported device.")


# ==================================================
# 9. TRAIN MODEL
# ==================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
)

print("\nStarting fine-tuning...")

start_train = time.perf_counter()

trainer.train()

train_seconds = time.perf_counter() - start_train

print(
    f"\nTraining time: {train_seconds / 60:.2f} minutes"
)


# ==================================================
# 10. EVALUATE ON UNTOUCHED TEST SET
# ==================================================

print("\nEvaluating on the final test set...")

start_test = time.perf_counter()

test_output = trainer.predict(test_dataset)

test_seconds = time.perf_counter() - start_test

y_true = test_df["label"].to_numpy()
predictions = np.argmax(test_output.predictions, axis=1)

print(f"\nTraining articles:   {len(train_df)}")
print(f"Validation articles: {len(val_df)}")
print(f"Final test articles: {len(test_df)}")

print(f"Training time: {train_seconds / 60:.2f} minutes")
print(f"Test prediction time: {test_seconds:.2f} seconds")

print(
    f"\nAccuracy: "
    f"{accuracy_score(y_true, predictions) * 100:.2f}%"
)

print(
    "Fake News Precision:",
    round(
        precision_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        4,
    ),
)

print(
    "Fake News Recall:",
    round(
        recall_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        4,
    ),
)

print(
    "Fake News F1:",
    round(
        f1_score(
            y_true, predictions, pos_label=0, zero_division=0
        ),
        4,
    ),
)

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Fake News", "Real News"],
        zero_division=0,
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )
)


# ==================================================
# 11. SAVE MODEL AND TOKENIZER
# ==================================================

print("\nSaving final model...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"Model saved to: {OUTPUT_DIR}")
print("Training and evaluation completed.")
