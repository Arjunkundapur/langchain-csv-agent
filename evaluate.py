"""Evaluate tool execution against known facts in the synthetic CSV."""

import argparse
import json
from dataclasses import dataclass
from time import perf_counter

from langchain_core.messages import AIMessage, ToolMessage

from agent import build_workflow, positive_timeout


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    tool: str
    arguments: dict[str, str]
    expected: int | dict[str, int | float]


CASES = (
    EvalCase("row-count", "How many rows are in the sample?", "row_count", {}, 5),
    EvalCase("missing-values", "How many revenue values are missing?", "missing_values", {}, {"revenue": 1}),
    EvalCase("spread", "What is the interquartile range of revenue?", "quartiles",
             {"column": "revenue"}, {"iqr": 95, "count": 4}),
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
    ),
    EvalCase(
        "paired-correlation",
        "How many complete pairs are used for the Pearson correlation between orders and revenue?",
        "numeric_correlation",
        {"first_column": "orders", "second_column": "revenue"},
        {"paired_rows": 3, "missing_pair_rows": 2},
    ),
)


def replay_model(case: EvalCase):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class ToolReplayModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return ToolReplayModel(messages=iter([
        AIMessage(content="", tool_calls=[{"id": case.name, "name": case.tool, "args": case.arguments}]),
        AIMessage(content="The tool call completed."),
    ]))


def evaluate_case(case: EvalCase, model) -> dict:
    messages = build_workflow(model).invoke(
        {"messages": [{"role": "user", "content": case.question}]},
        config={"recursion_limit": 12},
    )["messages"]

    matching_calls = {
        call["id"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == case.tool and call["args"] == case.arguments
    }
    for message in messages:
        if not isinstance(message, ToolMessage) or message.status != "success" or message.tool_call_id not in matching_calls:
            continue
        try:
            actual = json.loads(message.text)
        except json.JSONDecodeError:
            continue
        if isinstance(case.expected, dict):
            if isinstance(actual, dict) and all(actual.get(key) == value for key, value in case.expected.items()):
                return {"case": case.name, "passed": True}
        elif actual == case.expected:
            return {"case": case.name, "passed": True}

    reason = "unexpected_tool_result" if matching_calls else "expected_tool_call_missing"
    return {"case": case.name, "passed": False, "reason": reason}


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
