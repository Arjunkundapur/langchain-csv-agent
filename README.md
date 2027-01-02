# LangChain CSV Agent

[Run the local FastAPI and Chroma stack with native Ollama](SETUP.md)

A Python CLI that uses LangChain's `create_agent` to answer questions about a bundled synthetic CSV. A LangGraph workflow runs the agent as a subgraph, then extracts the final answer for the CLI. The agent can count rows, find blank cells, count rows by category, and summarize numeric columns across the full sample or by category.

## Setup and tests

Use Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests use a deterministic chat model and need no model server or API key. To test only the CSV functions with the Python standard library, run `python -m unittest -v test_csv_tools`.

Run `python agent.py --schema` to inspect the bundled file offline. The JSON output includes row count, column names, observed types, and missing-value counts. Run `python agent.py --profile revenue` to inspect a numeric column offline. It prints the count, total, range, mean, and median from the same tool used by the agent. Add `--group-by region` to that profile command for per-region statistics and missing-value counts, or `--share-by region` for each region's share of the total. Use `--where region North` with the profile command to summarize rows matching an exact, case-sensitive value. Offline inspection needs only the base dependencies.

## Evaluate tool execution

Run the evaluation suite locally with the base dependencies:

```sh
python evaluate.py
```

The suite replays expected tool choices through the real LangGraph workflow and compares tool outputs with known facts about the sample. It prints a JSON report and exits with status 1 when any case fails. Every tool has at least one case. Five cases also require the final reply to state the right number, so a model that calls the right tool but misreports its result fails. When the expected call is missing, the report lists the calls the model made instead. GitHub Actions runs the replay suite and MCP integration test on pull requests and updates to `main`. To evaluate a local model's tool selection and results, install the optional Ollama backend and run:

```sh
python evaluate.py --model YOUR_LOCAL_MODEL --case filtered-total
```

## Use an Ollama model locally

Start Ollama and install a model that supports tool calling. Then install the optional integration and pass your local model name.

```sh
python -m pip install -r requirements-live.txt
python agent.py --model YOUR_LOCAL_MODEL "How many rows are there, and which columns have missing values?"
python agent.py --model YOUR_LOCAL_MODEL "What is the average revenue, excluding blanks?"
python agent.py --model YOUR_LOCAL_MODEL "What is the median revenue for North?"
python agent.py --model YOUR_LOCAL_MODEL "How many data rows are there in each region?"
python agent.py --model YOUR_LOCAL_MODEL "What is the total revenue in each region?"
python agent.py --model YOUR_LOCAL_MODEL "Which columns are numeric, and how many rows have a value in each?"
python agent.py --json --model YOUR_LOCAL_MODEL "How many rows are there?"
python agent.py --model YOUR_LOCAL_MODEL "What is the Pearson correlation between orders and revenue?"
```

The sample has five rows. Revenue totals 1,060 across the four populated rows, with a mean of 265 and a median of 270. A total is unavailable when there are no numeric values. A numeric summary can filter on one column using a case-sensitive exact value and reports how many rows matched. Grouped summaries report the number of numeric values and blank values for each category, plus a separate count of rows with a blank category. The agent tools read only the bundled `sample.csv`.

Pearson correlation uses only rows with values in both columns and reports how many rows were omitted. The coefficient is unavailable for fewer than two pairs or a constant column.

Small models sometimes return an empty reply with no tool call. The workflow then asks once more before reporting that there is no answer.

JSON mode prints the answer and an ordered list of executed tool names and execution statuses. A call the tool rejects, such as an unknown column, has the status `error`. The list is empty when the workflow completes without a tool call. This output is local and works with or without Langfuse.

Ollama HTTP operations time out after 120 seconds by default. For a slow first model load, pass a larger value with `--timeout`, such as `--timeout 180`. If the CLI cannot connect, start the local Ollama server and try again.

## Optional Langfuse tracing

Tracing is off by default. To enable it, use Python 3.11 or later and install the optional dependencies:

```sh
python -m pip install -r requirements-tracing.txt
```

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in your shell using your project settings. Set `LANGFUSE_BASE_URL` to the URL for your cloud region or self-hosted instance. If you omit it, the SDK uses its default endpoint. Keep credentials out of source control.

```sh
python agent.py --langfuse --model YOUR_LOCAL_MODEL "What is the median revenue for North?"
```

This sends the question, model messages, and tool inputs and outputs to the configured Langfuse project. Ollama still generates answers locally. Open the `csv-question` trace in Langfuse to review the graph and tool spans.

If the installed tracing client fails during initialization, the CLI prints a warning to standard error and continues with the local answer. JSON output stays on standard output.

## Serve CSV tools over MCP

Install the optional MCP server dependency and launch the server through an MCP client:

```sh
python -m pip install -r requirements-mcp.txt
```

In your client's MCP server configuration, use the absolute path to your virtual environment's Python as the command and the absolute path to `mcp_server.py` as its sole argument. Select stdio transport. The server exposes the same read-only tools as the LangGraph agent, limited to the bundled synthetic CSV. The server needs neither Ollama nor credentials.

Run `python -m unittest -v test_mcp_server` to verify discovery and tool calls over a real local stdio connection.

## Row-level retrieval and generation

Use this separate LangChain CLI for record lookups. For totals, counts and other
whole-file questions, use the original CSV tools above. A shortlist cannot
establish completeness.

With Ollama running, install the live dependencies and try a lookup:

```sh
python -m pip install -r requirements-live.txt
ollama pull all-minilm
python rag.py "What revenue was recorded for North with 12 orders?"
ollama pull qwen2.5:0.5b
python rag.py --model qwen2.5:0.5b "What revenue was recorded for North with 12 orders?"
```

Each invocation embeds the five records from sample.csv in memory. Row IDs
start at 1 after the header and change if the file is reordered. Cosine search
returns four candidates. The second stage combines cosine similarity (55%),
IDF-weighted query term coverage (30%) and an exact adjacent field/value match
in either order (15%). Scores are ranking signals, not probabilities.

Without a chat model the JSON shows both rankings. With a model, the prompt
includes only the best two records. The JSON includes the answer and the exact
source records supplied to the model. Check generated claims and citations
against those records. Neural search can return neighbors for unrelated questions.

### Measure retrieval quality

```sh
python evaluate_retrieval.py
python evaluate_retrieval.py --embedding-model all-minilm
```

The first command runs offline in CI with TF-IDF vectors and fails if any
reranked mean is below 0.90 or any individual question loses recall, MRR or nDCG against the baseline. The second measures the live neural encoder.
Both report each ranking and macro averages across eight labelled questions.
Recall@2 measures how many relevant rows were found, MRR@2 rewards finding the
first relevant row early, and nDCG@2 rewards putting all relevant rows near the
top. The labels cover this tiny sample only. They do not measure answer accuracy
or predict quality on other datasets.

If the answer is just a citation, has no row citation or cites a row outside
the supplied context, the CLI displays the retrieved records instead. This
checks citation IDs and requires numeric literals in the answer to appear in the cited rows. Different numeric formatting may trigger the fallback. A model can still misinterpret a valid source.

### When the agent abstains

For answer generation, a question must share at least one whole term with the
retrieved rows. Matching ignores case and recognizes sales, order, regions,
blank and empty as aliases. An unrelated input such as "s" returns no sources
and skips the chat model. Raw rankings remain available for debugging.
This conservative check can reject paraphrases with no shared terms, and a
shared term alone does not guarantee the question is answerable.

### Record quality and paired metrics

The agent and MCP server expose three additional read-only tools.
`duplicate_rows` groups identical trimmed records and reports one-based data
row numbers. `missing_patterns` counts combinations of blank fields, counting
each record once. `paired_ratio("revenue", "orders")` divides totals over the
same three complete records (820 / 30). A zero denominator or no pairs yields
a null ratio. This differs from averaging individual row ratios.

### Inspect and evaluate without a model server

Run `python rag.py --offline "South revenue"` with the base dependencies to
inspect TF-IDF and reranked candidates. Offline mode does not generate answers.
For row lookups, the phrase "N orders" requires an exact orders field in the
shortlist. Use the analytics tools for comparisons and aggregations. Generated
answers mentioning a known sample region must cite a row for that region.
These checks do not prove that every value is associated with the right field.

The retrieval report includes four negative questions. A false match means
the evidence check would let the question reach generation. Offline CI fails
on any such match. The agent replay and live reports include elapsed_ms per
case and slowest_case, including unsuccessful attempts. Timings include graph
construction and tool execution, so compare runs in the same mode.

### Comparing groups and distributions

The agent and MCP server support these read-only queries.

- `grouped_ratio("region", "revenue", "orders")` uses complete pairs within each region. Empty groups and zero denominators have no ratio.
- `grouped_missing("region", "orders")` reports missing fractions using each group's own row count. Both grouped tools count blank group keys separately.
- `grouped_share("region", "revenue")` ranks groups by their part of the total. North holds 660 of 1,060, or about 62%. Rows with a blank group are left out of the total and counted separately. Shares are null when any group total is negative or the overall total is zero, because the parts no longer describe a whole.
- `top_rows("revenue", 2)` returns original row IDs, including ties at the cutoff.
- `quartiles("revenue")` uses inclusive interpolation and excludes blanks. The sample IQR is 95. Fewer than two observations yields null quartiles.
- `outlier_rows("revenue")` flags values outside the quartiles by more than 1.5 times the IQR, with their row IDs. Fewer than four observations yields null fences.
