"""Read-only summaries of the bundled synthetic CSV."""

import csv
import math
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import StatisticsError, correlation, median, quantiles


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


def describe_columns() -> dict[str, object]:
    """List sample columns with their observed value types and nonblank counts."""
    columns, rows = _read_sample()
    descriptions = []
    for column in columns:
        populated = 0
        numeric = 0
        for row in rows:
            value = (row.get(column) or "").strip()
            if not value:
                continue
            populated += 1
            try:
                _parse_number(value, column)
            except ValueError:
                continue
            numeric += 1

        if not populated:
            kind = "empty"
        elif numeric == populated:
            kind = "numeric"
        elif numeric:
            kind = "mixed"
        else:
            kind = "text"
        descriptions.append({"name": column, "type": kind, "populated": populated, "missing": len(rows) - populated})

    return {"row_count": len(rows), "columns": descriptions}


def category_counts(column: str) -> dict[str, object]:
    """Count rows in each category for a sample column and report blanks separately."""
    columns, rows = _read_sample()
    if column not in columns:
        return {"error": "Unknown column", "columns": columns}

    counts = Counter((row.get(column) or "").strip() for row in rows)
    missing = counts.pop("", 0)
    return {"column": column, "counts": dict(sorted(counts.items())), "missing": missing}


def numeric_summary(
    column: str, *, filter_column: str | None = None, filter_value: str | None = None,
) -> dict[str, object]:
    """Return numeric statistics including mean and median, optionally filtered by an exact value."""
    columns, rows = _read_sample()
    if (filter_column is None) != (filter_value is None):
        return {"error": "Supply both filter_column and filter_value"}
    if column not in columns or (filter_column is not None and filter_column not in columns):
        return {"error": "Unknown column", "columns": columns}

    if filter_column is not None and filter_value is not None:
        filter_value = filter_value.strip()
        rows = [row for row in rows if (row.get(filter_column) or "").strip() == filter_value]

    numbers = []
    for row in rows:
        value = (row.get(column) or "").strip()
        if not value:
            continue
        try:
            numbers.append(_parse_number(value, column))
        except ValueError as exc:
            return {"error": str(exc)}
    summary = _summarize_numbers(numbers)
    if filter_column is not None:
        summary["filter"] = {"column": filter_column, "value": filter_value}
        summary["matched_rows"] = len(rows)
    return summary


def grouped_numeric_summary(group_column: str, value_column: str) -> dict[str, object]:
    """Return numeric totals and other summary statistics by category, with blank counts."""
    columns, rows = _read_sample()
    if group_column not in columns or value_column not in columns:
        return {"error": "Unknown column", "columns": columns}

    values_by_group: dict[str, list[Decimal]] = {}
    missing_by_group: Counter[str] = Counter()
    missing_group_rows = 0
    for row in rows:
        group = (row.get(group_column) or "").strip()
        if not group:
            missing_group_rows += 1
            continue
        numbers = values_by_group.setdefault(group, [])
        value = (row.get(value_column) or "").strip()
        if not value:
            missing_by_group[group] += 1
            continue
        try:
            numbers.append(_parse_number(value, value_column))
        except ValueError as exc:
            return {"error": str(exc)}

    return {
        "group_column": group_column,
        "value_column": value_column,
        "groups": {
            group: {**_summarize_numbers(numbers), "missing_value_rows": missing_by_group[group]}
            for group, numbers in sorted(values_by_group.items())
        },
        "missing_group_rows": missing_group_rows,
    }


def numeric_correlation(first_column: str, second_column: str) -> dict[str, object]:
    """Measure Pearson correlation between two numeric columns using complete pairs."""
    columns, rows = _read_sample()
    if first_column not in columns or second_column not in columns:
        return {"error": "Unknown column", "columns": columns}

    first_values = []
    second_values = []
    for row in rows:
        first = (row.get(first_column) or "").strip()
        second = (row.get(second_column) or "").strip()
        if not first or not second:
            continue
        try:
            first_value = float(_parse_number(first, first_column))
            second_value = float(_parse_number(second, second_column))
        except ValueError as error:
            return {"error": str(error)}
        if not math.isfinite(first_value) or not math.isfinite(second_value):
            return {"error": "Value is too large for correlation"}
        first_values.append(first_value)
        second_values.append(second_value)

    try:
        pearson_r = correlation(first_values, second_values)
    except (StatisticsError, OverflowError):
        pearson_r = None
    if pearson_r is not None and not math.isfinite(pearson_r):
        pearson_r = None
    return {
        "columns": [first_column, second_column],
        "paired_rows": len(first_values),
        "missing_pair_rows": len(rows) - len(first_values),
        "pearson_r": pearson_r,
    }


def _parse_number(value: str, column: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{column} is not numeric") from exc
    if not number.is_finite():
        raise ValueError(f"{column} contains a non-finite value")
    return number


def _summarize_numbers(numbers: list[Decimal]) -> dict:
    if not numbers:
        return {"count": 0, "total": None, "min": None, "max": None, "mean": None, "median": None}
    total = sum(numbers)
    return {
        "count": len(numbers),
        "total": float(total),
        "min": float(min(numbers)),
        "max": float(max(numbers)),
        "mean": float(total / len(numbers)),
        "median": float(median(numbers)),
    }


def duplicate_rows() -> dict[str, object]:
    """Count exact duplicate rows after trimming whitespace, with one-based data row IDs."""
    columns, rows = _read_sample()
    groups = {}
    for i, row in enumerate(rows, 1):
        key = tuple((row.get(column) or "").strip() for column in columns)
        groups.setdefault(key, []).append(i)
    repeated = [ids for ids in groups.values() if len(ids) > 1]
    return {"distinct_rows": len(groups), "extra_rows": len(rows) - len(groups),
            "duplicate_groups": repeated}


def missing_patterns() -> dict[str, object]:
    """Count complete records and combinations of columns missing together."""
    columns, rows = _read_sample()
    patterns = Counter(tuple(c for c in columns if not (row.get(c) or "").strip()) for row in rows)
    complete = patterns.pop((), 0)
    return {"complete_rows": complete, "incomplete_rows": len(rows) - complete,
            "patterns": [{"columns": list(key), "rows": count} for key, count in patterns.most_common()]}


def paired_ratio(numerator: str, denominator: str) -> dict[str, object]:
    """Divide summed numerator by summed denominator over complete pairs, e.g. revenue per order."""
    columns, rows = _read_sample()
    if numerator not in columns or denominator not in columns:
        return {"error": "Unknown column", "columns": columns}
    return _ratio(rows, numerator, denominator)


def _ratio(rows, numerator, denominator):
    top = bottom = Decimal(0)
    count = 0
    for row in rows:
        x, y = ((row.get(c) or "").strip() for c in (numerator, denominator))
        if not x or not y:
            continue
        try:
            top += _parse_number(x, numerator)
            bottom += _parse_number(y, denominator)
        except ValueError as exc:
            return {"error": str(exc)}
        count += 1
    ratio = float(top / bottom) if bottom else None
    if ratio is not None and not math.isfinite(ratio):
        return {"error": "Ratio is too large"}
    return {"ratio": ratio, "paired_rows": count, "missing_pair_rows": len(rows) - count}


def _groups(rows, column):
    groups = {}
    for row in rows:
        groups.setdefault((row.get(column) or "").strip(), []).append(row)
    return groups, len(groups.pop("", []))


def grouped_ratio(group_column: str, numerator: str, denominator: str) -> dict[str, object]:
    """Compute the ratio of paired sums per group, such as revenue per order by region."""
    columns, rows = _read_sample()
    if not {group_column, numerator, denominator} <= set(columns):
        return {"error": "Unknown column", "columns": columns}
    groups, missing = _groups(rows, group_column)
    return {"groups": {name: _ratio(group, numerator, denominator) for name, group in groups.items()},
            "missing_group_rows": missing}


def grouped_missing(group_column: str, column: str) -> dict[str, object]:
    """Report blank counts and missing fractions for a column by category."""
    columns, rows = _read_sample()
    if group_column not in columns or column not in columns:
        return {"error": "Unknown column", "columns": columns}
    groups, missing = _groups(rows, group_column)
    result = {}
    for name, group in groups.items():
        blanks = sum(not (row.get(column) or "").strip() for row in group)
        result[name] = {"rows": len(group), "missing": blanks, "fraction": blanks / len(group)}
    return {"groups": result, "missing_group_rows": missing}


def _numeric_rows(rows, column):
    values = []
    for i, row in enumerate(rows, 1):
        value = (row.get(column) or "").strip()
        if value:
            number = _parse_number(value, column)
            if not math.isfinite(float(number)):
                raise ValueError("Value too large")
            values.append((number, i))
    return values


def top_rows(column: str, limit: int = 3) -> dict[str, object]:
    """Rank populated numeric rows descending and include every tie at the cutoff."""
    columns, rows = _read_sample()
    if column not in columns:
        return {"error": "Unknown column", "columns": columns}
    if type(limit) is not int or limit < 1:
        return {"error": "Use a positive integer limit"}
    try:
        values = _numeric_rows(rows, column)
    except ValueError as exc:
        return {"error": str(exc)}
    values.sort(key=lambda item: item[0], reverse=True)
    cutoff = values[min(limit, len(values)) - 1][0] if values else None
    return {"rows": [{"source": f"row-{i}", "value": float(x)} for x, i in values if x >= cutoff],
            "missing": len(rows) - len(values)}


def quartiles(column: str) -> dict[str, object]:
    """Compute inclusive quartiles and interquartile range over populated numeric cells."""
    columns, rows = _read_sample()
    if column not in columns:
        return {"error": "Unknown column", "columns": columns}
    try:
        values = [x for x, _ in _numeric_rows(rows, column)]
    except ValueError as exc:
        return {"error": str(exc)}
    if len(values) < 2:
        return {"count": len(values), "q1": None, "median": None, "q3": None, "iqr": None}
    low, middle, high = quantiles(values, method="inclusive")
    if not math.isfinite(float(high - low)):
        return {"error": "Interquartile range too large"}
    return {"count": len(values), "q1": float(low), "median": float(middle),
            "q3": float(high), "iqr": float(high - low)}


def outlier_rows(column: str) -> dict[str, object]:
    """Flag numeric rows outside the inclusive quartiles' 1.5 IQR fences."""
    columns, rows = _read_sample()
    if column not in columns:
        return {"error": "Unknown column", "columns": columns}
    try:
        values = _numeric_rows(rows, column)
    except ValueError as exc:
        return {"error": str(exc)}
    if len(values) < 4:
        return {"count": len(values), "fences": None, "outliers": []}
    low, _, high = quantiles([x for x, _ in values], method="inclusive")
    spread = high - low
    lower, upper = low - Decimal("1.5") * spread, high + Decimal("1.5") * spread
    if not all(math.isfinite(float(x)) for x in (lower, upper)):
        return {"error": "Outlier fences too large"}
    return {"count": len(values), "fences": {"lower": float(lower), "upper": float(upper)},
            "outliers": [{"source": f"row-{i}", "value": float(x)}
                         for x, i in values if x < lower or x > upper]}


def grouped_share(group_column: str, value_column: str) -> dict[str, object]:
    """Return each group's share of a numeric column's total, largest first, such as revenue share by region."""
    columns, rows = _read_sample()
    if group_column not in columns or value_column not in columns:
        return {"error": "Unknown column", "columns": columns}
    groups, missing_groups = _groups(rows, group_column)
    totals = {}
    missing_values = 0
    try:
        for name, group in groups.items():
            values = [value for value, _ in _numeric_rows(group, value_column)]
            missing_values += len(group) - len(values)
            totals[name] = sum(values) if values else None
    except ValueError as exc:
        return {"error": str(exc)}

    known = [total for total in totals.values() if total is not None]
    overall = sum(known)
    if not math.isfinite(float(overall)):
        return {"error": "Total too large"}
    # Shares only describe parts of a whole when no group total is negative.
    additive = overall > 0 and min(known) >= 0
    ranked = sorted(totals.items(), key=lambda item: (item[1] is None, -(item[1] or 0), item[0]))
    return {
        "total": float(overall) if known else None,
        "groups": [{
            "group": name,
            "total": None if total is None else float(total),
            "share": float(total / overall) if additive and total is not None else None,
        } for name, total in ranked],
        "missing_value_rows": missing_values,
        "missing_group_rows": missing_groups,
    }


CSV_TOOLS = (
    grouped_share,
    outlier_rows,
    grouped_ratio,
    grouped_missing,
    top_rows,
    quartiles,
    duplicate_rows,
    missing_patterns,
    paired_ratio,
    row_count,
    describe_columns,
    missing_values,
    numeric_summary,
    category_counts,
    grouped_numeric_summary,
    numeric_correlation,
)
