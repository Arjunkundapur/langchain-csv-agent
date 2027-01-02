"""Ask a tool-capable local model questions about sample.csv."""

import argparse
import json
import math
import os
import sys

from langgraph.graph import END, START, MessagesState, StateGraph
from langchain_core.messages import HumanMessage, ToolMessage
from typing_extensions import TypedDict

from csv_tools import CSV_TOOLS, describe_columns, grouped_numeric_summary, grouped_share, numeric_summary


RETRY_PROMPT = "Your last reply was empty. Call a CSV tool to answer the question."


class ToolEvidence(TypedDict):
    name: str
    status: str


class CsvWorkflowState(MessagesState):
    answer: str
    tools_used: list[ToolEvidence]


def build_agent(model):
    from langchain.agents import create_agent

    return create_agent(
        model=model,
        tools=CSV_TOOLS,
        system_prompt=(
            "Answer questions about the bundled synthetic CSV. Use the CSV tools "
            "for dataset facts, use describe_columns when a column name or type is unclear, "
            "report counts and missing values when relevant, "
            "and explain when the available tools cannot answer a question."
        ),
    )


def tool_status(message: ToolMessage) -> str:
    # CSV tools return {"error": ...} instead of raising, so the model can correct its arguments.
    return "error" if message.text.startswith('{"error":') else message.status


def finalize_answer(state: CsvWorkflowState):
    answer = state["messages"][-1].text.strip()
    tools_used: list[ToolEvidence] = [
        {"name": message.name, "status": tool_status(message)}
        for message in state["messages"]
        if isinstance(message, ToolMessage) and message.name
    ]
    return {"answer": answer or "The model returned no text answer.", "tools_used": tools_used}


def needs_retry(state: CsvWorkflowState):
    messages = state["messages"]
    return not messages[-1].text.strip() and all(message.text != RETRY_PROMPT for message in messages)


def request_retry(state: CsvWorkflowState):
    return {"messages": [HumanMessage(RETRY_PROMPT)]}


def build_workflow(model):
    graph = StateGraph(CsvWorkflowState)
    graph.add_node("csv_agent", build_agent(model))
    graph.add_node("request_retry", request_retry)
    graph.add_node("finalize_answer", finalize_answer)
    graph.add_edge(START, "csv_agent")
    graph.add_conditional_edges("csv_agent", needs_retry, {True: "request_retry", False: "finalize_answer"})
    graph.add_edge("request_retry", "csv_agent")
    graph.add_edge("finalize_answer", END)
    return graph.compile()


def positive_timeout(value):
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a positive number of seconds.") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Use a positive number of seconds.")
    return seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Locally installed Ollama model with tool calling")
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--schema", action="store_true", help="Print the bundled CSV schema locally as JSON")
    offline.add_argument("--profile", metavar="COLUMN", help="Print numeric statistics for a bundled CSV column")
    profile_scope = parser.add_mutually_exclusive_group()
    profile_scope.add_argument("--group-by", metavar="COLUMN", help="Group an offline numeric profile by a CSV column")
    profile_scope.add_argument("--share-by", metavar="COLUMN", help="Print each group's share of the profiled column's total")
    profile_scope.add_argument("--where", nargs=2, metavar=("COLUMN", "VALUE"), help="Filter an offline profile by an exact value")
    parser.add_argument(
        "--timeout", type=positive_timeout, default=120,
        help="Ollama HTTP timeout in seconds (default: %(default)s)",
    )
    parser.add_argument("--langfuse", action="store_true", help="Send traces to the configured Langfuse project")
    parser.add_argument("--json", action="store_true", help="Print the answer and executed tool names and statuses as JSON")
    parser.add_argument("question", nargs="?")
    args = parser.parse_args(argv)
    if args.group_by is not None and args.profile is None:
        parser.error("--group-by requires --profile.")
    if args.share_by is not None and args.profile is None:
        parser.error("--share-by requires --profile.")
    if args.where is not None and args.profile is None:
        parser.error("--where requires --profile.")
    if args.schema or args.profile is not None:
        if args.question is not None or args.model is not None or args.langfuse:
            parser.error("Offline inspection runs without a question, model, or tracing.")
        if args.schema:
            result = describe_columns()
        elif args.where is not None:
            column, value = args.where
            result = numeric_summary(args.profile, filter_column=column, filter_value=value)
        elif args.share_by is not None:
            result = grouped_share(args.share_by, args.profile)
        elif args.group_by is None:
            result = numeric_summary(args.profile)
        else:
            result = grouped_numeric_summary(args.group_by, args.profile)
        if "error" in result:
            parser.error(result["error"])
        print(json.dumps(result, ensure_ascii=False))
        return
    if not args.model:
        parser.error("--model is required to ask a question.")
    question = (args.question or "").strip()
    if not question:
        parser.error("Enter a question about the sample CSV.")

    try:
        from httpx import ConnectError, TimeoutException
        from langchain_ollama import ChatOllama
        from langgraph.errors import GraphRecursionError
        from ollama import ResponseError
    except ImportError:
        parser.error("Install the local backend with python -m pip install -r requirements-live.txt")

    config = {"recursion_limit": 12, "run_name": "csv-question"}
    langfuse = None
    if args.langfuse:
        if not all(os.getenv(key, "").strip() for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
            parser.error("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable tracing.")
        try:
            from langfuse import get_client
            from langfuse.langchain import CallbackHandler
        except ImportError:
            parser.error("Install tracing with python -m pip install -r requirements-tracing.txt")
        try:
            client = get_client()
            handler = CallbackHandler()
        except Exception:
            print("Could not initialize Langfuse tracing. Continuing with the local workflow.", file=sys.stderr)
        else:
            langfuse = client
            config["callbacks"] = [handler]

    workflow = build_workflow(
        ChatOllama(model=args.model, temperature=0, client_kwargs={"timeout": args.timeout}),
    )
    try:
        result = workflow.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config=config,
        )
    except TimeoutException:
        parser.exit(
            1,
            f"Ollama timed out after {args.timeout:g} seconds. Increase --timeout for a cold start or use a smaller local model.\n",
        )
    except ConnectError:
        parser.exit(1, "Could not connect to Ollama. Start the local server and try again.\n")
    except ResponseError as error:
        if error.status_code == 404:
            parser.exit(1, f"Ollama could not find model {args.model!r}. Use ollama list to check the installed model names.\n")
        parser.exit(1, f"Ollama rejected the request (HTTP {error.status_code}). Check the model and server logs.\n")
    except GraphRecursionError:
        parser.exit(1, "The agent reached its tool-call limit. Try a narrower question.\n")
    finally:
        if langfuse is not None:
            try:
                langfuse.flush()
            except Exception:
                print("Could not flush the Langfuse trace.", file=sys.stderr)
    if args.json:
        print(json.dumps({"answer": result["answer"], "tools_used": result["tools_used"]}, ensure_ascii=False))
    else:
        print(result["answer"])


if __name__ == "__main__":
    main()
