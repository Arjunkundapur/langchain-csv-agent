"""Evaluate tool execution against known facts in the synthetic CSV."""

import argparse
import json
import re
from dataclasses import dataclass
from time import perf_counter

from langchain_core.messages import AIMessage, ToolMessage

from agent import build_workflow, positive_timeout


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    tool: str
    arguments: dict[str, str | int]
    expected: int | dict[str, object]
    answer: int | None = None  # A number the final reply must state.


CASES = (
    EvalCase("row-count", "How many rows are in the sample?", "row_count", {}, 5),
    EvalCase("missing-values", "How many revenue values are missing?", "missing_values", {}, {"revenue": 1}),
    EvalCase("spread", "What is the interquartile range of revenue?", "quartiles",
             {"column": "revenue"}, {"iqr": 95, "count": 4}, answer=95),
    EvalCase("duplicates", "How many extra duplicate rows?", "duplicate_rows", {}, {"extra_rows": 0}),
    EvalCase("completeness", "How many records have no missing fields?", "missing_patterns", {},
             {"complete_rows": 3, "incomplete_rows": 2}),
    EvalCase("per-order", "What is total revenue per order over complete pairs?", "paired_ratio",
             {"numerator": "revenue", "denominator": "orders"}, {"ratio": 820 / 30, "paired_rows": 3}),
    EvalCase("revenue-share", "What share of total revenue comes from each region?", "grouped_share",
             {"group_column": "region", "value_column": "revenue"}, {"total": 1060, "missing_value_rows": 1}),
    EvalCase(
        "filtered-total",
        "What is the total revenue for North?",
        "numeric_summary",
        {"column": "revenue", "filter_column": "region", "filter_value": "North"},
        {"total": 660, "matched_rows": 2},
        answer=660,
    ),
    EvalCase(
        "paired-correlation",
        "How many complete pairs are used for the Pearson correlation between orders and revenue?",
        "numeric_correlation",
        {"first_column": "orders", "second_column": "revenue"},
        {"paired_rows": 3, "missing_pair_rows": 2},
    ),
    EvalCase("column-types", "Which columns are numeric?", "describe_columns", {}, {"row_count": 5}),
    EvalCase("region-counts", "How many rows are there in each region?", "category_counts", {"column": "region"},
             {"counts": {"East": 1, "North": 2, "South": 1, "West": 1}, "missing": 0}),
    EvalCase("region-totals", "What is the total revenue in each region?", "grouped_numeric_summary",
             {"group_column": "region", "value_column": "revenue"},
             {"groups": {"North": {"total": 660}, "South": {"total": 160},
                         "West": {"total": 240}, "East": {"total": None}}}, answer=660),
    EvalCase("region-per-order", "What is revenue per order in each region?", "grouped_ratio",
             {"group_column": "region", "numerator": "revenue", "denominator": "orders"},
             {"groups": {"North": {"ratio": 30}, "South": {"ratio": 20}, "East": {"ratio": None}}}, answer=30),
    EvalCase("region-missing", "What fraction of order values is missing in each region?", "grouped_missing",
             {"group_column": "region", "column": "orders"},
             {"groups": {"North": {"fraction": 0}, "West": {"fraction": 1}}}),
    EvalCase("top-revenue", "Which 2 rows have the highest revenue?", "top_rows", {"column": "revenue", "limit": 2},
             {"rows": [{"source": "row-1", "value": 360}, {"source": "row-5", "value": 300}]}, answer=360),
    EvalCase("outliers", "Are there any revenue outliers?", "outlier_rows", {"column": "revenue"},
             {"count": 4, "outliers": []}),
)


def replay_model(case: EvalCase):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class ToolReplayModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return ToolReplayModel(messages=iter([
        AIMessage(content="", tool_calls=[{"id": case.name, "name": case.tool, "args": case.arguments}]),
        AIMessage(content=f"The tool call completed. Answer: {case.answer}"),
    ]))


def matches(actual, expected) -> bool:
    """Compare exactly, except that dictionaries may contain extra keys."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and matches(actual[key], value) for key, value in expected.items())
    return actual == expected


def states(text: str, number: int) -> bool:
    return number in map(float, re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "")))


def evaluate_case(case: EvalCase, model) -> dict:
    messages = build_workflow(model).invoke(
        {"messages": [{"role": "user", "content": case.question}]},
        config={"recursion_limit": 12},
    )["messages"]

    calls = [call for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
    matching_calls = {call["id"] for call in calls if call["name"] == case.tool and call["args"] == case.arguments}
    for message in messages:
        if not isinstance(message, ToolMessage) or message.status != "success" or message.tool_call_id not in matching_calls:
            continue
        try:
            actual = json.loads(message.text)
        except json.JSONDecodeError:
            continue
        if matches(actual, case.expected):
            reply = messages[-1].text
            if case.answer is not None and not states(reply, case.answer):
                return {"case": case.name, "passed": False, "reason": "answer_missing_fact", "answer": reply}
            return {"case": case.name, "passed": True}

    if matching_calls:
        return {"case": case.name, "passed": False, "reason": "unexpected_tool_result"}
    return {"case": case.name, "passed": False, "reason": "expected_tool_call_missing",
            "calls": [{"name": call["name"], "args": call["args"]} for call in calls]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Use a tool-capable local Ollama model for tool selection")
    parser.add_argument("--timeout", type=positive_timeout, default=30, help="Ollama HTTP timeout in seconds")
    parser.add_argument("--case", choices=[case.name for case in CASES], help="Run one evaluation case")
    args = parser.parse_args(argv)

    live_model = None
    if args.model:
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            parser.error("Install the local backend with python -m pip install -r requirements-live.txt")
        live_model = ChatOllama(model=args.model, temperature=0, client_kwargs={"timeout": args.timeout})

    results = []
    for case in CASES:
        if args.case and case.name != args.case:
            continue
        start = perf_counter()
        if live_model is None:
            result = evaluate_case(case, replay_model(case))
        else:
            try:
                result = evaluate_case(case, live_model)
            except Exception as error:
                result = {"case": case.name, "passed": False, "reason": type(error).__name__}
        result["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
        results.append(result)

    passed = sum(item["passed"] for item in results)
    print(json.dumps({
        "mode": "ollama" if live_model is not None else "replay",
        "passed": passed,
        "total": len(results),
        "slowest_case": max(results, key=lambda item: item["elapsed_ms"])["case"] if results else None,
        "cases": results,
    }))
    return int(passed != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
