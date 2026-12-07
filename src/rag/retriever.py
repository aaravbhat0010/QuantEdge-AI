import json
import duckdb
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "quant_edge.duckdb"


# Convert database results into dictionaries
def fetch_rows(con, query, params):
    result = con.execute(query, params)
    columns = [c[0] for c in result.description]

    return [
        dict(zip(columns, row))
        for row in result.fetchall()
    ]


# Financial retrieval tool
def retrieve(ticker, as_of_date):

    ticker = ticker.strip().upper()
    as_of_date = date.fromisoformat(as_of_date)

    if not date(2016, 1, 4) <= as_of_date <= date(2023, 12, 28):
        raise ValueError("Date outside historical dataset coverage.")

    # Open database without permission to modify it
    con = duckdb.connect(str(DB), read_only=True)

    try:
        con.execute("SET TimeZone = 'UTC'")

        # Retrieve financial and market information
        market = fetch_rows(con, """
            SELECT
                ticker,
                date,
                adjusted_close,
                return_1d,
                return_5d,
                return_20d,
                rsi_14,
                volatility_20,
                news_count,
                sentiment_mean,
                revenue,
                net_income,
                net_profit_margin,
                federal_funds_rate,
                unemployment_rate,
                volatility_index
            FROM master_dataset
            WHERE ticker = ?
              AND date <= CAST(? AS DATE)
            ORDER BY date DESC
            LIMIT 1
        """, [ticker, as_of_date])

        if not market:
            raise ValueError("No historical market data found.")

        market_date = market[0]["date"].date()

        # Retrieve recent financial news and FinBERT scores
        news = fetch_rows(con, """
            SELECT
                published_at,
                headline,
                publisher,
                url,
                sentiment_score,
                predicted_sentiment
            FROM news_sentiment
            WHERE ticker = ?
              AND published_at < CAST(? AS DATE)
              AND published_at >=
                  CAST(? AS DATE) - INTERVAL '7 days'
            ORDER BY published_at DESC
            LIMIT 10
        """, [ticker, market_date, market_date])

        # Retrieve historical Chronos-2 V8 predictions
        forecast = fetch_rows(con, """
            SELECT
                date,
                target_date,
                q10,
                q50,
                q90
            FROM chronos2_lora_v8_test
            WHERE ticker = ?
              AND date = CAST(? AS DATE)
        """, [ticker, market_date])

        # Package all retrieved information
        return {
            "ticker": ticker,
            "requested_date": as_of_date,
            "market_date": market_date,
            "market_data": market,
            "recent_news": news,
            "historical_forecast": forecast,
            "forecast_model": "Chronos-2 LoRA V8",
            "data_type": "Historical research data"
        }

    finally:
        con.close()


# Test our retrieval tool
if __name__ == "__main__":
    result = retrieve("NVDA", "2023-12-14")
    print(json.dumps(result, indent=2, default=str))
