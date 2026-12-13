"""Ask a tool-capable local model questions about sample.csv."""

import argparse
import math

from csv_tools import category_counts, describe_columns, grouped_numeric_summary, missing_values, numeric_summary, row_count


def build_agent(model):
    from langchain.agents import create_agent

    return create_agent(
        model=model,
        tools=[row_count, describe_columns, missing_values, numeric_summary, category_counts, grouped_numeric_summary],
        system_prompt=(
            "Answer questions about the bundled synthetic CSV. Use the CSV tools "
            "for dataset facts, use describe_columns when a column name or type is unclear, "
            "report counts and missing values when relevant, "
            "and explain when the available tools cannot answer a question."
        ),
    )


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
    parser.add_argument("--model", required=True, help="Locally installed Ollama model with tool calling")
    parser.add_argument(
        "--timeout", type=positive_timeout, default=120,
        help="Ollama HTTP timeout in seconds (default: %(default)s)",
    )
    parser.add_argument("question")
    args = parser.parse_args(argv)

    try:
        from httpx import ConnectError, TimeoutException
        from langchain_ollama import ChatOllama
        from langgraph.errors import GraphRecursionError
        from ollama import ResponseError
    except ImportError:
        parser.error("Install the local backend with python -m pip install -r requirements-live.txt")

    agent = build_agent(
        ChatOllama(model=args.model, temperature=0, client_kwargs={"timeout": args.timeout}),
    )
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": args.question}]},
            config={"recursion_limit": 12},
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
    print(result["messages"][-1].text)


if __name__ == "__main__":
    main()
