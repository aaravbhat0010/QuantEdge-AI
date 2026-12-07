import re

COMPANY_NAMES = {
    "NVDA": ["Nvidia"],
    "AAPL": ["Apple"],
    "MSFT": ["Microsoft"],
    "GOOGL": ["Google", "Alphabet"],
    "META": ["Meta", "Facebook"],
    "AMZN": ["Amazon"],
    "TSLA": ["Tesla"],
    "AMD": ["Advanced Micro Devices"],
    "JPM": ["JPMorgan", "JP Morgan"],
    "JNJ": ["Johnson & Johnson"],
    "NFLX": ["Netflix"]
}


def filter_news(ticker, articles):

    names = [ticker] + COMPANY_NAMES.get(ticker, [])

    pattern = re.compile(
        r"\b(?:" +
        "|".join(re.escape(name) for name in names) +
        r")\b",
        re.IGNORECASE
    )

    return [
        article for article in articles
        if pattern.search(article["headline"])
    ]
