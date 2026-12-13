
import os
import requests
from predict_distilbert import predict_news

API_KEY = os.getenv("NEWSAPI_KEY")

TOP_HEADLINES_URL = "https://newsapi.org/v2/top-headlines"
EVERYTHING_URL = "https://newsapi.org/v2/everything"


def fetch_articles(api_key):
    """Fetch news articles using NewsAPI with fallback options."""

    attempts = [
        (
            "India top headlines",
            TOP_HEADLINES_URL,
            {"country": "in", "pageSize": 10},
        ),
        (
            "English top headlines",
            TOP_HEADLINES_URL,
            {"language": "en", "pageSize": 10},
        ),
        (
            "Latest English news",
            EVERYTHING_URL,
            {
                "q": "news",
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": 10,
            },
        ),
    ]

    for description, url, params in attempts:
        print(f"\nFetching {description}...")

        request_params = {**params, "apiKey": api_key}
        response = requests.get(
            url, params=request_params, timeout=20
        )

        try:
            data = response.json()
        except ValueError:
            data = {}

        print("HTTP status:", response.status_code)
        print("API status:", data.get("status"))
        print("API message:", data.get("message", "None"))
        print("Total results:", data.get("totalResults", 0))

        if response.status_code != 200:
            # Authentication and plan errors will not be fixed by fallback.
            if response.status_code in (401, 403):
                return response.status_code, data, []
            continue

        articles = data.get("articles") or []
        if articles:
            return response.status_code, data, articles

    return response.status_code, data, []


def process_prediction(
    news_text,
    headline_title="User Custom Input",
    article_url=None,
):
    """Run DistilBERT and display its prediction."""

    if not isinstance(news_text, str) or not news_text.strip():
        print("No usable news text was provided.")
        return

    print("\n===== DISTILBERT RESULT =====")
    print("Headline:", headline_title)

    if article_url:
        print("Article URL:", article_url)

    result = predict_news(news_text)

    print("\nPrediction:", result["prediction"])
    print("Fake probability:", result["fake_probability"], "%")
    print("Real probability:", result["real_probability"], "%")
    print("Verification:", result.get(
        "verification", "Not independently verified"
    ))
    print(
        "\nImportant: This is a model prediction, "
        "not independent fact verification."
    )


def main():
    print("=== FAKE NEWS DETECTION SYSTEM ===")
    print("1. Fetch current news using NewsAPI")
    print("2. Enter a headline or article manually")

    choice = input("\nSelect option (1 or 2, or q to quit): ").strip()

    if choice.lower() == "q":
        return

    if choice == "2":
        title = input("\nEnter the headline: ").strip()
        if not title:
            print("Headline cannot be empty.")
            return

        article_text = input(
            "Enter the article text or summary (optional): "
        ).strip()

        # Include more context when available.
        news_text = f"{title}. {article_text}".strip()
        process_prediction(news_text, headline_title=title)
        return

    if choice != "1":
        print("Invalid option. Please select 1 or 2.")
        return

    if not API_KEY:
        print("ERROR: NEWSAPI_KEY is not set.")
        print('Set it in your terminal with: export NEWSAPI_KEY="YOUR_KEY"')
        return

    try:
        status_code, data, articles = fetch_articles(API_KEY)

        if status_code != 200:
            print("\nNewsAPI request failed.")
            print("Details:", data.get("message", "Unknown API error"))
            print("Check your API key and subscription limits.")
            return

        if not articles:
            print("\nNo articles were returned by NewsAPI.")
            return

        print("\n===== CURRENT NEWS =====\n")

        for i, article in enumerate(articles, start=1):
            print(f"{i}. {article.get('title') or 'No title'}")
            print("Source:", (article.get("source") or {}).get("name"))
            print("Published:", article.get("publishedAt"))
            print()

        selection = input(
            "Choose a headline number (or q to quit): "
        ).strip()

        if selection.lower() == "q":
            return

        if not selection.isdigit():
            print("Please enter a valid number.")
            return

        index = int(selection) - 1

        if not 0 <= index < len(articles):
            print("Number is outside the available range.")
            return

        article = articles[index]

        title = article.get("title") or ""
        description = article.get("description") or ""
        content = article.get("content") or ""

        # NewsAPI content can be truncated, but may add useful context.
        news_text = " ".join(
            part.strip()
            for part in (title, description, content)
            if part and part.strip()
        )

        process_prediction(
            news_text=news_text,
            headline_title=title,
            article_url=article.get("url"),
        )

    except requests.RequestException as error:
        print("Network/API request error:", error)
    except Exception as error:
        print("Unexpected error:", error)


if __name__ == "__main__":
    main()