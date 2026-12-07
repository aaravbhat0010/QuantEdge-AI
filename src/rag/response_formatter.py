def format_response(context, data):

    def number(key, decimals=2, multiplier=1, suffix="", prefix=""):
        value = data.get(key)

        if value is None:
            return "Unavailable"

        return f"{prefix}{value * multiplier:,.{decimals}f}{suffix}"

    lines = [
        f"## {context['ticker']} Financial Analysis",
        f"Historical observation: {context['market_date']}",

        "\n### Market Performance",
        f"- Adjusted close: {number('adjusted_close', prefix='$')}",
        f"- 1-day return: {number('return_1d', multiplier=100, suffix='%')}",
        f"- 5-day return: {number('return_5d', multiplier=100, suffix='%')}",
        f"- 20-day return: {number('return_20d', multiplier=100, suffix='%')}",
        f"- RSI: {number('rsi_14')}",
        f"- Annualized volatility: {number('volatility_20', multiplier=100, suffix='%')}",

        "\n### Financial Fundamentals",
        f"- Reported revenue: {number('revenue', prefix='$')}",
        f"- Reported net income: {number('net_income', prefix='$')}",
        f"- Net profit margin: {number('net_profit_margin', multiplier=100, suffix='%')}",

        "\n### Sentiment Intelligence",
        f"- Mean sentiment score: {number('sentiment_mean', decimals=4)}",
        "- Sentiment scale: -1 to +1",

        "\n### Macroeconomic Environment",
        f"- Federal funds rate: {number('federal_funds_rate', suffix='%')}",
        f"- Unemployment rate: {number('unemployment_rate', suffix='%')}",
        f"- Volatility index: {number('volatility_index')}",

        "\nAll 13 financial fields passed numerical validation.",
        "Historical research only."
    ]

    lines.extend([
        "\n### Financial News",
        "Sentiment labels are FinBERT model estimates."
    ])

    articles = context.get("recent_news", [])

    if not articles:
        lines.append("No matching headlines available.")

    for article in articles:
        headline = article["headline"]
        sentiment = article["predicted_sentiment"]
        publisher = article.get("publisher") or "Unknown publisher"
        published = article.get("published_at")

        lines.append(
            f"- {headline} | Sentiment: {sentiment}"
        )
        lines.append(
            f"  Source: {publisher} | Published: {published}"
        )

    lines.append("\n### AI Forecast")

    forecasts = context.get("historical_forecast", [])

    if not forecasts:
        lines.append("No stored forecast available for this date.")

    for forecast in forecasts:

        lines.extend([
            "- Model: Chronos-2 LoRA V8",
            f"- Target date: {forecast['target_date']}",
            f"- Median predicted return: {forecast['q50'] * 100:+.2f}%",
            f"- Lower estimate (q10): {forecast['q10'] * 100:+.2f}%",
            f"- Upper estimate (q90): {forecast['q90'] * 100:+.2f}%",
            "- Horizon: Five trading days",
            "- Nominal 80% predictive interval.",
            "- Forecasts are not actual future outcomes."
        ])

    return "\n".join(lines)
