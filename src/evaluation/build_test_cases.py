import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

tickers = (
    ROOT / "configs" / "tickers.txt"
).read_text().split()

test_cases = []

for ticker in tickers:

    test_cases.append({
        "ticker": ticker,
        "as_of_date": "2023-12-14",
        "question": (
            f"Analyze {ticker}'s financial performance "
            "on December 14, 2023."
        )
    })

output = ROOT / "configs" / "agent_test_cases.json"

output.write_text(
    json.dumps(test_cases, indent=2)
)

print("Test cases created:", len(test_cases))
print("Saved to:", output)

print("\nFirst three test cases:")
print(json.dumps(test_cases[:3], indent=2))
