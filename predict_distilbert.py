import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =========================
# CONFIGURATION
# =========================

MODEL_DIR = "distilbert_fake_news"
MAX_LENGTH = 256
UNCERTAIN_THRESHOLD = 70.0

# =========================
# LOAD MODEL
# =========================

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
except Exception as error:
    raise RuntimeError(
        f"Could not load model from '{MODEL_DIR}'. "
        "Make sure you have trained the model and that the folder exists."
    ) from error

# Choose the best available device
if torch.cuda.is_available():
    device = torch.device("cuda")
elif (
    hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
):
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()

print("Model loaded successfully.")
print("Model running on:", device)
print("Number of output classes:", model.config.num_labels)

# =========================
# CHECK LABEL MAPPING
# =========================

id2label = getattr(model.config, "id2label", {}) or {}

print("Model label mapping:", id2label)

# This project expects:
# Class 0 = Fake
# Class 1 = Real

if model.config.num_labels != 2:
    raise ValueError(
        "This code expects a model with exactly two classes."
    )


def get_label_name(class_id):
    """Return the expected label name for each class."""

    configured_label = str(id2label.get(class_id, "")).upper()

    # Use the project's expected mapping if the config contains
    # generic labels such as LABEL_0 and LABEL_1.
    if configured_label in ("LABEL_0", "LABEL_1", ""):
        return "Fake" if class_id == 0 else "Real"

    # Recognize meaningful labels saved in the model configuration.
    if "FAKE" in configured_label:
        return "Fake"
    if "REAL" in configured_label:
        return "Real"

    # Unknown mappings should not be silently treated as verified.
    return f"Class {class_id}"


# =========================
# PREDICT NEWS
# =========================

def predict_news(news_text):
    if not isinstance(news_text, str) or not news_text.strip():
        raise ValueError(
            "Please provide a non-empty news headline or article."
        )

    # Tokenize the input
    inputs = tokenizer(
        news_text.strip(),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    # Move tensors to the selected device
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Run inference
    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(
            outputs.logits, dim=-1
        )[0].detach().cpu()

    # Get scores for both classes
    class_0_score = probabilities[0].item() * 100
    class_1_score = probabilities[1].item() * 100

    class_0_name = get_label_name(0)
    class_1_name = get_label_name(1)

    print("\n--- MODEL SCORES (NOT FACT-CHECK RESULTS) ---")
    print(f"Class 0 ({class_0_name}): {class_0_score:.2f}%")
    print(f"Class 1 ({class_1_name}): {class_1_score:.2f}%")
    print(
        f"Score total: "
        f"{class_0_score + class_1_score:.2f}%"
    )

    predicted_class = int(probabilities.argmax().item())
    confidence = probabilities[predicted_class].item() * 100
    predicted_label = get_label_name(predicted_class)

    # Only interpret labels when the mapping is understood
    known_mapping = (
        {class_0_name, class_1_name} == {"Fake", "Real"}
    )

    if not known_mapping:
        prediction = (
            "Unknown class mapping - check model configuration"
        )
    elif confidence < UNCERTAIN_THRESHOLD:
        prediction = "Uncertain - needs independent verification"
    elif predicted_label == "Fake":
        prediction = "Fake News (model prediction only)"
    else:
        prediction = "Real News (model prediction only)"

    if known_mapping:
        fake_probability = (
            class_0_score if class_0_name == "Fake"
            else class_1_score
        )
        real_probability = (
            class_0_score if class_0_name == "Real"
            else class_1_score
        )
    else:
        fake_probability = None
        real_probability = None

    return {
        "prediction": prediction,
        "fake_probability": (
            round(fake_probability, 2)
            if fake_probability is not None else None
        ),
        "real_probability": (
            round(real_probability, 2)
            if real_probability is not None else None
        ),
        "model_score": round(confidence, 2),
        "verification": "Not independently verified",
    }


# =========================
# DIAGNOSTIC TESTS
# =========================

def diagnose_model():
    """Check how the model responds to different example texts."""

    test_cases = [
        (
            "Example 1 - Election reporting",
            "The election commission announced the official "
            "results of the state election today."
        ),
        (
            "Example 2 - Extraordinary claim",
            "Scientists claim that drinking ordinary water "
            "makes people invisible for two hours."
        ),
        (
            "Example 3 - Economic reporting",
            "The central bank published its latest monetary "
            "policy statement on interest rates and inflation."
        ),
    ]

    for name, text in test_cases:
        print("\n" + "=" * 55)
        print(name)
        result = predict_news(text)
        print("Prediction:", result["prediction"])
        print("Fake probability:", result["fake_probability"])
        print("Real probability:", result["real_probability"])

    print("\nThese are diagnostic examples, not verified news.")


# =========================
# MAIN MENU
# =========================

if __name__ == "__main__":
    print("\n===== DISTILBERT FAKE NEWS DETECTOR =====")
    print("1. Check a news headline or article")
    print("2. Run diagnostic tests")

    choice = input("\nChoose an option (1 or 2): ").strip()

    if choice == "2":
        diagnose_model()

    elif choice == "1":
        news = input(
            "\nEnter the news headline or article:\n"
        ).strip()

        try:
            result = predict_news(news)

            print("\n===== DISTILBERT RESULT =====")
            print("Prediction:", result["prediction"])
            print(
                "Fake probability:",
                result["fake_probability"], "%"
            )
            print(
                "Real probability:",
                result["real_probability"], "%"
            )
            print("Model score:", result["model_score"], "%")
            print("Verification:", result["verification"])

        except ValueError as error:
            print("Input error:", error)
        except Exception as error:
            print("Prediction failed:", error)

    else:
        print("Invalid choice. Please enter 1 or 2.")