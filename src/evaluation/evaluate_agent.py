import sys
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src" / "rag"))

from question_parser import parse_question, ask_qwen
from retriever import retrieve

cases = json.loads(
    (ROOT / "configs/agent_test_cases.json").read_text()
)

FIELDS = [
    "adjusted_close",
    "return_1d",
    "return_5d",
    "return_20d",
    "rsi_14",
    "volatility_20",
    "sentiment_mean",
    "revenue",
    "net_income",
    "net_profit_margin",
    "federal_funds_rate",
    "unemployment_rate",
    "volatility_index"
]


def evaluate(case):

    start = time.perf_counter()

    # Get reference answers directly from DuckDB
    reference = retrieve(
        case["ticker"],
        case["as_of_date"]
    )["market_data"][0]

    # Test whether Qwen understands the question
    parameters = parse_question(case["question"])

    parser_correct = (
        parameters["ticker"] == case["ticker"]
        and parameters["as_of_date"] == case["as_of_date"]
    )

    # Retrieve data using Qwen's extracted parameters
    context = retrieve(**parameters)

    prompt = f"""
Extract the following financial fields from the
supplied data: {", ".join(FIELDS)}.

Return only a JSON object containing these fields.
Preserve original numerical units and precision.
Do not convert decimals to percentages.
Use null for missing values.
Do not invent values.
"""

    answer = ask_qwen([
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": json.dumps({
                "question": case["question"],
                "data": context["market_data"]
            }, default=str)
        }
    ], max_tokens=768).strip()

    if answer.startswith("```"):
        answer = answer.split("\n", 1)[1]
        answer = answer.rsplit("```", 1)[0]

    predicted = json.loads(answer)

    results = []

    # Compare each answer against the database
    for field in FIELDS:

        expected = reference.get(field)
        actual = predicted.get(field)

        if field not in predicted:
            status = "missing"

        elif expected is None:
            status = "correct" if actual is None else "incorrect"

        elif actual is None:
            status = "missing"

        elif type(actual) in (int, float):
            status = "correct" if math.isclose(
                expected,
                actual,
                rel_tol=0.0001,
                abs_tol=0.000001
            ) else "incorrect"

        else:
            status = "incorrect"

        results.append({
            "field": field,
            "expected": expected,
            "actual": actual,
            "status": status
        })

    correct = sum(
        r["status"] == "correct" for r in results
    )

    return {
        "ticker": case["ticker"],
        "parser_correct": parser_correct,
        "correct": correct,
        "total": len(FIELDS),
        "accuracy": correct / len(FIELDS) * 100,
        "latency_seconds": time.perf_counter() - start,
        "details": results
    }


# Start with five companies
results = []

for case in cases:

    print("\nTesting:", case["ticker"], flush=True)

    try:
        result = evaluate(case)
        results.append(result)

        print("Parser correct:", result["parser_correct"])
        print("Correct fields:", result["correct"],
              "/", result["total"])
        print("Accuracy:", round(result["accuracy"], 2), "%")
        print("Latency:", round(result["latency_seconds"], 2), "s")

        for item in result["details"]:
            if item["status"] != "correct":
                print("Mismatch:", item)

    except Exception as error:
        results.append({
            "ticker": case["ticker"],
            "error": str(error)
        })
        print("FAILED:", error)

output = ROOT / "experiments/agent_evaluation_full.json"
output.parent.mkdir(exist_ok=True)

output.write_text(json.dumps(results, indent=2, default=str))

print("\nResults saved:", output)
