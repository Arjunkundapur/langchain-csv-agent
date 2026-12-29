"""Local, single-worker CSV retrieval service."""
import hashlib
import json
import os
from contextlib import contextmanager
from functools import lru_cache
from threading import Lock

import httpx
from fastapi import FastAPI, HTTPException
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import ResponseError
from pydantic import BaseModel, Field

from csv_tools import _read_sample, numeric_summary
from rag import Hit, RowIndex, answer

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHROMA = os.getenv("CHROMA_URL", "http://localhost:8000")
MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")
EMBED = "all-minilm"
app = FastAPI(title="CSV RAG")
lock = Lock()


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=512, pattern=r"\S")


class Grounded(BaseModel):
    answer: str = Field(min_length=1, description="A sentence with the requested value")
    sources: list[str] = Field(min_length=1, description="Supporting record IDs such as row-1")


class ChromaStore:
    def __init__(self, client, digest):
        self.client = client
        self.digest = digest

    def ready(self, documents):
        key = hashlib.sha256(json.dumps([self.digest, documents]).encode()).hexdigest()
        path = "/api/v2/tenants/default_tenant/databases/default_database/collections"
        data = self.client.post(path, json={
            "name": "csv-" + key[:32], "get_or_create": True,
            "configuration": {"hnsw": {"space": "cosine"}},
        }).raise_for_status().json()
        self.path = f"{path}/{data['id']}"
        return self.client.get(self.path + "/count").raise_for_status().json() == len(documents)

    def upsert(self, documents, vectors):
        self.client.post(self.path + "/upsert", json={
            "ids": [f"row-{i+1}" for i in range(len(documents))],
            "embeddings": vectors, "documents": documents,
        }).raise_for_status()

    def query(self, vector, count):
        data = self.client.post(self.path + "/query", json={
            "query_embeddings": [vector], "n_results": count,
            "include": ["documents", "distances"],
        }).raise_for_status().json()
        return [Hit(source, doc, 1-distance, 1-distance)
                for source, doc, distance in zip(data["ids"][0], data["documents"][0],
                                                 data["distances"][0], strict=True)]


def models():
    response = httpx.get(OLLAMA + "/api/tags", timeout=3).raise_for_status()
    return {m["name"].removesuffix(":latest"): m["digest"] for m in response.json()["models"]}


@lru_cache(maxsize=1)
def get_index(digest):
    encoder = OllamaEmbeddings(model=EMBED, base_url=OLLAMA, client_kwargs={"timeout": 60})
    return RowIndex(encoder, ChromaStore(httpx.Client(base_url=CHROMA, timeout=10), digest))


@app.get("/health")
def health():
    try:
        httpx.get(CHROMA + "/api/v2/heartbeat", timeout=2).raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Chroma heartbeat unavailable.") from exc
    try:
        installed = models()
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Ollama model list unavailable.") from exc
    missing = [name for name in (EMBED, MODEL) if not installed.get(name.removesuffix(":latest"))]
    if missing:
        raise HTTPException(503, {"missing_models": missing})
    return {"status": "ready", "chat": MODEL, "embedding": EMBED}


@contextmanager
def active_index():
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "A local inference is already running.")
    try:
        digest = models().get(EMBED)
        if not digest:
            raise HTTPException(503, "Pull all-minilm in Ollama.")
        yield get_index(digest)
    except (httpx.HTTPError, ResponseError, ConnectionError) as exc:
        get_index.cache_clear()
        raise HTTPException(503, "Check Chroma, Ollama and the configured models.") from exc
    finally:
        lock.release()


@app.post("/retrieve")
def retrieve(request: Question):
    """Compare raw vector and reranked candidates without calling the chat model."""
    with active_index() as index:
        before, after = index.search(request.question)
        return {"baseline": before, "reranked": after}


@app.post("/ask")
def ask(request: Question):
    with active_index() as index:
        chat = ChatOllama(model=MODEL, base_url=OLLAMA, temperature=0, num_ctx=2048,
                          num_predict=192, format=Grounded.model_json_schema(),
                          client_kwargs={"timeout": 120})
        config = {}
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse.langchain import CallbackHandler
            config["callbacks"] = [CallbackHandler()]
        return answer(request.question, index, chat.with_config(config),
                      structured=Grounded)


@app.get("/records/{source}")
def record(source: str):
    """Look up the original CSV fields for a citation such as row-2."""
    _, rows = _read_sample()
    for number, row in enumerate(rows, 1):
        if source == f"row-{number}":
            return {"source": source, "fields": row}
    raise HTTPException(404, "Unknown CSV row identifier.")


@app.get("/profile/{column}")
def profile(column: str, filter_column: str | None = None, filter_value: str | None = None):
    """Calculate exact-scope CSV statistics without model inference or a retrieval cutoff."""
    result = numeric_summary(column, filter_column=filter_column, filter_value=filter_value)
    if "error" in result:
        raise HTTPException(422, result["error"])
    return result
