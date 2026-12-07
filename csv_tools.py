"""Read-only summaries of the bundled synthetic CSV."""

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


SAMPLE = Path(__file__).with_name("sample.csv")


def _read_sample():
    with SAMPLE.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def row_count() -> int:
    """Return the number of data rows in the sample CSV."""
    _, rows = _read_sample()
    return len(rows)


def missing_values() -> dict[str, int]:
    """Count blank values in each column of the sample CSV."""
    columns, rows = _read_sample()
    return {
        column: sum(not (row.get(column) or "").strip() for row in rows)
        for column in columns
    }


def numeric_summary(column: str) -> dict:
    """Return count, min, max, and mean for a numeric sample column, excluding blanks."""
    columns, rows = _read_sample()
    if column not in columns:
        return {"error": "Unknown column", "columns": columns}

    numbers = []
    for row in rows:
        value = (row.get(column) or "").strip()
        if not value:
            continue
        try:
            number = Decimal(value)
        except InvalidOperation:
            return {"error": f"{column} is not numeric"}
        if not number.is_finite():
            return {"error": f"{column} contains a non-finite value"}
        numbers.append(number)

    if not numbers:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(numbers),
        "min": float(min(numbers)),
        "max": float(max(numbers)),
        "mean": float(sum(numbers) / len(numbers)),
    }
