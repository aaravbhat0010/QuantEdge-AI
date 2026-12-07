import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src/rag"))

from agent_v3 import run_agent

cases = [
    ("NVDA", "2023-12-14", "2023-12-14",
     "Analyze NVIDIA on December 14, 2023."),

    ("AAPL", "2022-06-15", "2022-06-15",
     "How was Apple performing on June 15, 2022?"),

    ("MSFT", "2023-03-15", "2023-03-15",
     "Give me Microsoft's financial analysis for March 15, 2023."),

    ("JNJ", "2021-06-15", "2021-06-15",
     "Analyze Johnson & Johnson on June 15, 2021."),

    ("AMD", "2023-12-17", "2023-12-15",
     "Analyze AMD on December 17, 2023.")
]

results = []

for ticker, requested, observed, question in cases:

    print("\nTesting:", ticker, requested, flush=True)
    start = time.perf_counter()

    try:
        result = run_agent(question)

        checks = {
            "ticker_correct":
                result["parameters"]["ticker"] == ticker,

            "requested_date_correct":
                result["parameters"]["as_of_date"] == requested,

            "observation_date_correct":
                str(result["context"]["market_date"]) == observed,

            "output_validation":
                result["validation"]["valid"],

            "report_generated":
                bool(result["answer"].strip()),

            "news_section":
                "### Financial News" in result["answer"],

            "forecast_section":
                "### AI Forecast" in result["answer"]
        }

        passed = all(checks.values())

        record = {
            "ticker": ticker,
            "question": question,
            "checks": checks,
            "passed": passed,
            "latency_seconds": time.perf_counter() - start,
            "answer": result["answer"]
        }

        for name, success in checks.items():
            print(name, "PASS" if success else "FAIL")

    except Exception as error:
        passed = False
        record = {
            "ticker": ticker,
            "question": question,
            "passed": False,
            "error": str(error)
        }
        print("Error:", error)

    results.append(record)

    print("Overall:", "PASS" if passed else "FAIL")

passed = sum(r["passed"] for r in results)

print("\nFINAL RESULTS")
print("Tests passed:", passed, "/", len(cases))
print("Pass rate:", passed / len(cases) * 100, "%")

output = ROOT / "experiments/agent_end_to_end.json"
output.write_text(json.dumps(results, indent=2))

print("Results saved:", output)
