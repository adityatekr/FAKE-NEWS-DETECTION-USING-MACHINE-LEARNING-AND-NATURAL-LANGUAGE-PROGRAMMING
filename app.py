import re
import traceback

import numpy as np
import torch
import shap

from flask import Flask, render_template, request
from lime.lime_text import LimeTextExplainer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_DIR = "distilbert_fake_news"
MAX_LENGTH = 256
LIME_SAMPLES = 200

device = torch.device(
    "mps" if hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

# This project uses class 0 = Fake and class 1 = Real.
# Confirm these labels match your model's training configuration.
CLASS_NAMES = ["Fake", "Real"]

lime_explainer = LimeTextExplainer(
    class_names=CLASS_NAMES,
    split_expression=r"\W+",
    random_state=42
)


# --------------------------------------------------
# TEXT PREPARATION AND PREDICTION
# --------------------------------------------------

def clean_text(text):
    text = str(text or "")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_proba(texts):
    """Return [Fake score, Real score] for each input string."""
    cleaned = [clean_text(text) for text in texts]

    encoded = tokenizer(
        cleaned,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1)

    return probabilities.detach().cpu().numpy()


def get_lime_explanation(text, predicted_class):
    """Explain the selected prediction with LIME."""
    explanation = lime_explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba,
        labels=[predicted_class],
        num_features=10,
        num_samples=LIME_SAMPLES
    )

    rows = []
    for word, score in explanation.as_list(label=predicted_class):
        rows.append({
            "word": word,
            "score": round(float(score), 4),
            "direction": "positive" if score >= 0 else "negative"
        })

    return rows


def get_shap_explanation(text, predicted_class):
    """Explain the selected class with SHAP's text masker."""
    masker = shap.maskers.Text(tokenizer)

    explainer = shap.Explainer(
        predict_proba,
        masker,
        output_names=CLASS_NAMES
    )

    # SHAP can be slower than LIME because it evaluates masked text.
    explanation = explainer([text], max_evals=100)

    values = np.asarray(explanation.values)
    tokens = explanation.data[0]

    # Expected shape: (samples, tokens, classes).
    if values.ndim == 3:
        scores = values[0, :, predicted_class]
    elif values.ndim == 2:
        scores = values[0]
    else:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

    rows = []
    for token, score in zip(tokens, scores):
        token = str(token).strip()

        if not token or token in tokenizer.all_special_tokens:
            continue

        rows.append({
            "word": token,
            "score": round(float(score), 4),
            "direction": "positive" if score >= 0 else "negative"
        })

    rows.sort(key=lambda item: abs(item["score"]), reverse=True)
    return rows[:15]


# --------------------------------------------------
# FLASK ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    fake_probability = None
    real_probability = None
    verification = "Not independently verified"
    error = None
    title = ""
    article = ""
    mode = "both"
    lime_words = []
    shap_words = []
    lime_error = None
    shap_error = None

    if request.method == "POST":
        title = request.form.get("title", "").strip()
        article = request.form.get("article", "").strip()
        mode = request.form.get("mode", "both")

        if mode == "headline":
            text_to_check = title
        elif mode == "article":
            text_to_check = article
        else:
            text_to_check = f"{title}. {article}".strip(" .")

        text_to_check = clean_text(text_to_check)

        if not text_to_check:
            error = "Please enter a headline or article before analyzing."
        else:
            try:
                scores = predict_proba([text_to_check])[0]
                predicted_class = int(np.argmax(scores))

                result = CLASS_NAMES[predicted_class]
                confidence = round(float(scores[predicted_class]) * 100, 2)
                fake_probability = round(float(scores[0]) * 100, 2)
                real_probability = round(float(scores[1]) * 100, 2)

                # LIME explanation
                try:
                    lime_words = get_lime_explanation(
                        text_to_check, predicted_class
                    )
                except Exception as exc:
                    app.logger.exception("LIME explanation failed")
                    lime_error = str(exc)

                # SHAP explanation
                try:
                    shap_words = get_shap_explanation(
                        text_to_check, predicted_class
                    )
                except Exception as exc:
                    app.logger.exception("SHAP explanation failed")
                    shap_error = str(exc)

            except Exception as exc:
                app.logger.exception("Prediction failed")
                error = f"Prediction failed: {exc}"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        fake_probability=fake_probability,
        real_probability=real_probability,
        verification=verification,
        error=error,
        title=title,
        article=article,
        mode=mode,
        lime_words=lime_words,
        shap_words=shap_words,
        lime_error=lime_error,
        shap_error=shap_error
    )


if __name__ == "__main__":
    app.run(debug=True)