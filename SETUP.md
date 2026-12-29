# Local RAG on macOS

The API sends embeddings and generation requests to native Ollama over
Docker Desktop's host bridge. The model stays on the Mac. Chroma stores
vectors in a named volume on the Compose network, with no published port.
The only published endpoint in the base stack is 127.0.0.1:8100.

Start Ollama and Docker Desktop, then run these commands in the project directory.

```sh
ollama pull all-minilm
ollama pull qwen2.5:3b
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:8100/health
curl -fsS http://127.0.0.1:8100/ask -H 'Content-Type: application/json' \
  -d '{"question":"What revenue was recorded for North with 12 orders?"}'
```

Open http://127.0.0.1:8100/docs for the interactive API. The example should
return 360 with row-1 as evidence. The first request embeds the bundled CSV.
A collection is identified by the rendered records and embedding model digest.
Rebuild after changing sample.csv. Restarting with the same data reuses the
stored embeddings. Use this endpoint for lookups, and the CSV agent for aggregates.

The API accepts a single request at a time with a 512-character question limit,
a 2,048-token model context and up to 192 generated tokens. A busy server returns
429. For 503, check Docker, ollama list and docker compose logs api chroma.
The health check verifies connectivity and model availability, not answer quality.
Use docker compose stop to free container memory and docker compose start to resume.
Avoid deleting the volume if you want to retain the index.

## Optional local Langfuse

The overlay adds six services. Leave it off on a memory-constrained machine.
Enabling it records generation prompts, including retrieved rows, and model responses.
Run the initialization command only once and keep .env.tracing private with the volumes.

```sh
python3 init_tracing.py
docker compose --env-file .env.tracing -f compose.yaml -f compose.tracing.yaml up -d
```

After migrations finish, sign in at http://localhost:3000 with admin@csv.local
and the CSV_ADMIN value in .env.tracing. Send another question and inspect the
CSV-RAG project. To return to the base stack without deleting data, run

```sh
docker compose --env-file .env.tracing -f compose.yaml -f compose.tracing.yaml down
docker compose up -d
```

## Optional AWS generation

Only the explicit CLI flag below sends your question and the two retrieved
records to an AWS model. AWS charges may apply. Use an authorized AWS profile,
region and Bedrock Converse model ID. The CLI embeds rows in memory locally.
The Docker API never falls back to AWS.

```sh
python -m pip install -r requirements-bedrock.txt
python rag.py --bedrock-model "$BEDROCK_MODEL_ID" "What was South revenue?"
```

## Verification

Install requirements-api.txt and requirements-mcp.txt before running
`python -m unittest -v`. The service tests mock model and vector network calls.
Use the live curl example above to confirm the full integration.

Use POST /retrieve with the same question JSON as /ask to compare the baseline
and reranked candidate lists, including scores and source text. This runs the
embedding model and Chroma only. Even unrelated questions may have nearest
neighbors. Use /ask for the evidence check and generated answer.

### Verify an answer in Swagger

Use GET /records/row-2 to see the original field values for a citation. Empty
cells are returned as empty strings. Unknown IDs return 404. For aggregates
use GET /profile/revenue or add both filter_column=region and filter_value=North
to check the two matching records (total 660). Invalid columns or incomplete
filters return 422. Neither endpoint needs a model or vector search.

GET /health distinguishes a failed Chroma heartbeat, an unreachable Ollama
model list and missing model names. A 503 for these dependencies does not
prevent direct CSV verification while the API process is running.
