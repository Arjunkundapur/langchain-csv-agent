"""Ask a tool-capable local model questions about sample.csv."""

import argparse

from csv_tools import missing_values, numeric_summary, row_count


def build_agent(model):
    from langchain.agents import create_agent

    return create_agent(
        model=model,
        tools=[row_count, missing_values, numeric_summary],
        system_prompt=(
            "Answer questions about the bundled synthetic CSV. Use the CSV tools "
            "for dataset facts, report counts and missing values when relevant, "
            "and explain when the available tools cannot answer a question."
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Locally installed Ollama model with tool calling")
    parser.add_argument("question")
    args = parser.parse_args()

    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        parser.error("Install the local backend with python -m pip install -r requirements-live.txt")

    agent = build_agent(ChatOllama(model=args.model, temperature=0))
    result = agent.invoke(
        {"messages": [{"role": "user", "content": args.question}]},
        config={"recursion_limit": 12},
    )
    print(result["messages"][-1].text)


if __name__ == "__main__":
    main()
