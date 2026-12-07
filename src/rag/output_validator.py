import math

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


def validate_output(predicted, reference):

    errors = []

    if not isinstance(predicted, dict):
        return {
            "valid": False,
            "errors": ["Invalid output structure"]
        }

    for field in FIELDS:

        expected = reference.get(field)
        actual = predicted.get(field)

        if field not in predicted:
            errors.append(f"{field}: Missing field")
            continue

        if expected is None:
            if actual is not None:
                errors.append(f"{field}: Invented value")
            continue

        if type(actual) not in (int, float):
            errors.append(f"{field}: Invalid numerical value")
            continue

        if not math.isfinite(actual):
            errors.append(f"{field}: Non-finite value")
            continue

        if not math.isclose(
            expected,
            actual,
            rel_tol=0.0001,
            abs_tol=0.000001
        ):
            errors.append(
                f"{field}: Expected {expected}, got {actual}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors
    }
