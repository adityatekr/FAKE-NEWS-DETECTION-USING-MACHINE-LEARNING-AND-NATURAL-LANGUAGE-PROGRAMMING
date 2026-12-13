import os
import requests
import numpy as np
import torch
import shap

from lime.lime_text import LimeTextExplainer
from predict_distilbert import predict_news, model, tokenizer, device

# ==================================================
# CONFIGURATION
# ==================================================

API_KEY = os.getenv("NEWSAPI_KEY")

TOP_HEADLINES_URL = "https://newsapi.org/v2/top-headlines"
EVERYTHING_URL = "https://newsapi.org/v2/everything"

MAX_LENGTH = 256
LIME_SAMPLES = 200
CLASS_NAMES = ["Fake", "Real"]

lime_explainer = LimeTextExplainer(
    class_names=CLASS_NAMES,
    random_state=42
)


# ==================================================
# DISTILBERT PROBABILITIES FOR LIME AND SHAP
# ==================================================

def distilbert_probabilities(texts):
    """Return DistilBERT scores for Fake and Real classes."""
    if isinstance(texts, str):
        texts = [texts]

    texts = [str(text) for text in texts]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    model.eval()

    with torch.inference_mode():
        outputs = model(**encoded)
        probabilities = torch.softmax(outputs.logits, dim=-1)

    return probabilities.detach().cpu().numpy()


# ==================================================
# LIME EXPLANATION
# ==================================================

def explain_with_lime(news_text):
    """Explain the selected DistilBERT prediction using LIME."""
    probabilities = distilbert_probabilities([news_text])[0]
    predicted_class = int(np.argmax(probabilities))

    explanation = lime_explainer.explain_instance(
        text_instance=news_text,
        classifier_fn=distilbert_probabilities,
        labels=[predicted_class],
        num_features=10,
        num_samples=LIME_SAMPLES
    )

    print("\n========== LIME EXPLANATION ==========")
    print("Explained class:", CLASS_NAMES[predicted_class])
    print("Positive scores support the selected class.")
    print("Negative scores oppose the selected class.\n")

    for word, weight in explanation.as_list(label=predicted_class):
        print(f"{word}: {weight:+.4f}")

    explanation.save_to_file("news_explanation.html")
    print("\nLIME report saved: news_explanation.html")


# ==================================================
# SHAP EXPLANATION
# ==================================================

def explain_with_shap(news_text):
    """Explain the selected DistilBERT prediction using SHAP."""
    print("\nGenerating SHAP explanation. Please wait...")

    predicted_class = int(
        np.argmax(distilbert_probabilities([news_text])[0])
    )

    masker = shap.maskers.Text(tokenizer)

    explainer = shap.Explainer(
        distilbert_probabilities,
        masker,
        output_names=CLASS_NAMES
    )

    explanation = explainer(
        [news_text],
        max_evals=100
    )

    values = np.asarray(explanation.values)
    tokens = explanation.data[0]

    # Typical text output: samples x tokens x classes.
    if values.ndim == 3:
        token_scores = values[0, :, predicted_class]
    elif values.ndim == 2:
        token_scores = values[0]
    else:
        raise ValueError(
            f"Unexpected SHAP output dimensions: {values.shape}"
        )

    print("\n========== SHAP EXPLANATION ==========")
    print("Explained class:", CLASS_NAMES[predicted_class])
    print("Positive scores push toward the selected class.")
    print("Negative scores push away from the selected class.\n")

    ranked_words = sorted(
        zip(tokens, token_scores),
        key=lambda item: abs(float(item[1])),
        reverse=True
    )

    for word, score in ranked_words[:15]:
        print(f"{word}: {float(score):+.4f}")

    # Save a SHAP interactive text visualization.
    try:
        shap_html = shap.plots.text(
            explanation[0],
            display=False
        )

        with open(
            "shap_explanation.html",
            "w",
            encoding="utf-8"
        ) as file:
            file.write("<!DOCTYPE html><html><head>")
            file.write('<meta charset="utf-8">')
            file.write("<title>SHAP News Explanation</title>")
            file.write("</head><body>")
            file.write("<h2>SHAP DistilBERT Explanation</h2>")
            file.write(shap.getjs())
            file.write(str(shap_html))
            file.write("</body></html>")

        print("\nSHAP report saved: shap_explanation.html")

    except Exception as error:
        print("\nCould not save SHAP HTML:", error)
        print("The SHAP word scores are printed above.")


# ==================================================
# FETCH CURRENT NEWS FROM NEWSAPI
# ==================================================

def fetch_articles(api_key):
    """Fetch Indian headlines, then try fallback endpoints."""
    params = {
        "country": "in",
        "pageSize": 10,
        "apiKey": api_key
    }

    print("Fetching top headlines for India...")

    response = requests.get(
        TOP_HEADLINES_URL,
        params=params,
        timeout=20
    )
    data = response.json()

    print("HTTP status:", response.status_code)
    print("API status:", data.get("status"))
    print("Total results:", data.get("totalResults"))

    articles = data.get("articles", [])

    if response.status_code == 200 and not articles:
        print("No Indian headlines. Trying global headlines...")

        params = {
            "language": "en",
            "pageSize": 10,
            "apiKey": api_key
        }

        response = requests.get(
            TOP_HEADLINES_URL,
            params=params,
            timeout=20
        )
        data = response.json()
        articles = data.get("articles", [])

    if response.status_code == 200 and not articles:
        print("No top headlines. Trying the latest news search...")

        params = {
            "q": "news",
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 10,
            "apiKey": api_key
        }

        response = requests.get(
            EVERYTHING_URL,
            params=params,
            timeout=20
        )
        data = response.json()
        articles = data.get("articles", [])

    return response.status_code, data, articles


# ==================================================
# PREDICTION AND EXPLANATION
# ==================================================

def process_prediction(
    news_text,
    headline_title="User Custom Input",
    article_url=None
):
    """Predict with DistilBERT, then explain the same model output."""
    if not news_text or not news_text.strip():
        print("No usable text is available.")
        return

    print("\n========== DISTILBERT RESULT ==========")
    print("Headline:", headline_title)

    if article_url:
        print("Article URL:", article_url)

    # Keep the existing prediction function.
    result = predict_news(news_text)

    print("\nPrediction:", result.get("prediction"))
    print("Fake score:", result.get("fake_probability"), "%")
    print("Real score:", result.get("real_probability"), "%")

    print(
        "\nReminder: these are model scores, "
        "not independent fact-check results."
    )

    # Both explainers now use DistilBERT, not fake_news_model.pkl.
    try:
        explain_with_lime(news_text)
    except Exception as error:
        print("\nLIME explanation failed:", error)

    try:
        explain_with_shap(news_text)
    except Exception as error:
        print("\nSHAP explanation failed:", error)


# ==================================================
# MAIN MENU
# ==================================================

def main():
    print("\n========================================")
    print("       VERITY AI - FAKE NEWS DETECTOR")
    print("========================================")
    print("1. Fetch current news headlines")
    print("2. Enter a headline or article manually")
    print("Q. Quit")

    choice = input("\nChoose an option: ").strip().lower()

    if choice == "q":
        print("Goodbye!")
        return

    if choice == "2":
        print("\nPaste or type your news text.")
        news_text = input("News text: ").strip()

        if not news_text:
            print("Error: Input cannot be empty.")
            return

        process_prediction(
            news_text=news_text,
            headline_title=news_text[:120]
        )
        return

    if choice == "1":
        if not API_KEY:
            print(
                "\nNEWSAPI_KEY is not set.\n"
                "Set your NewsAPI key in the environment, "
                "or choose option 2."
            )
            return

        try:
            status_code, data, articles = fetch_articles(API_KEY)

            if status_code != 200:
                print("NewsAPI request failed:", data.get("message"))
                return

            if not articles:
                print("No articles were returned by NewsAPI.")
                return

            print("\n========== CURRENT NEWS ==========\n")

            for number, article in enumerate(articles, start=1):
                print(f"{number}. {article.get('title') or 'No title'}")
                print(
                    "Source:",
                    (article.get("source") or {}).get("name")
                )
                print("Published:", article.get("publishedAt"))
                print()

            selected = input(
                "Choose a headline number, or Q to quit: "
            ).strip().lower()

            if selected == "q":
                return

            if not selected.isdigit():
                print("Please enter a valid number.")
                return

            index = int(selected) - 1

            if index < 0 or index >= len(articles):
                print("Number is outside the available range.")
                return

            article = articles[index]
            title = article.get("title") or ""
            description = article.get("description") or ""

            # NewsAPI may provide only a title and description,
            # not the complete article body.
            news_text = f"{title}. {description}".strip(" .")

            process_prediction(
                news_text=news_text,
                headline_title=title,
                article_url=article.get("url")
            )

        except requests.RequestException as error:
            print("Network/API request error:", error)
        except ValueError as error:
            print("Could not read the API response:", error)
        except Exception as error:
            print("Unexpected error:", error)

        return

    print("Invalid option. Please run the script again.")


if __name__ == "__main__":
    main()