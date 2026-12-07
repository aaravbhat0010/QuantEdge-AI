import re
import json
from urllib.request import Request, urlopen
from datetime import date
from pathlib import Path

URL = "http://127.0.0.1:8000/v1/chat/completions"

ROOT = Path(__file__).resolve().parents[2]

TICKERS = (
    ROOT / "configs" / "tickers.txt"
).read_text().split()


# Send a request to Qwen through vLLM
def ask_qwen(messages, max_tokens=256):

    payload = {
        "model": "quantedge-qwen",
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    request = Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    with urlopen(request, timeout=120) as response:
        result = json.load(response)

    return result["choices"][0]["message"]["content"]


# Extract financial retrieval parameters
def parse_question(question):

    # Guardrail 1: Reject relative dates
    if re.search(
        r"\b(today|tomorrow|yesterday|currently|latest|now|this week|this month|last week|last month)\b",
        question,
        re.IGNORECASE
    ):
        raise ValueError(
            "Only exact historical dates are supported."
        )


    system_prompt = f"""
You are a financial database query assistant.

Extract the company ticker and historical date
from the user's question.

Supported tickers:
{", ".join(TICKERS)}

Available dates:
2016-01-04 through 2023-12-28.

Return only valid JSON with these fields:
"ticker" and "as_of_date".

Use YYYY-MM-DD for dates.

If a company or exact date is missing,
unsupported, or ambiguous, return null
for the corresponding field.

Do not invent information.
Do not answer the financial question.
"""

    answer = ask_qwen([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ])

    answer = answer.strip()

    # Remove Markdown formatting if present
    if answer.startswith("```"):
        answer = answer.split("\n", 1)[1]
        answer = answer.rsplit("```", 1)[0]

    try:
        parameters = json.loads(answer)
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON response from model.")

    # Guardrail 2: Validate JSON structure
    if not isinstance(parameters, dict):
        raise ValueError(
            "Unable to extract valid financial query parameters."
        )

    # Validate Qwen's output
    ticker = parameters.get("ticker")
    as_of_date = parameters.get("as_of_date")

    if ticker not in TICKERS:
        raise ValueError("Missing or unsupported company.")

    if not isinstance(as_of_date, str):
        raise ValueError("Please provide an exact historical date.")

    parsed_date = date.fromisoformat(as_of_date)

    if not date(2016, 1, 4) <= parsed_date <= date(2023, 12, 28):
        raise ValueError("Date outside dataset coverage.")

    return {
        "ticker": ticker,
        "as_of_date": parsed_date.isoformat()
    }


if __name__ == "__main__":

    question = input("Ask a financial question: ")

    parameters = parse_question(question)

    print("\nQwen extracted:")
    print(json.dumps(parameters, indent=2))
