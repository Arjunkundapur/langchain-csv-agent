import importlib.util
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag import RowIndex, answer

if importlib.util.find_spec("fastapi") and importlib.util.find_spec("langchain_ollama"):
    import httpx
    import api
    from fastapi.testclient import TestClient
else:
    api = None


@unittest.skipIf(api is None, "Install requirements-api.txt")
class ServiceTest(unittest.TestCase):
    def test_structured_answer_verifies_rows(self):
        for raw, expected in [
            ('{"answer":"Revenue was 360.","sources":["row-1"]}', "Revenue was 360. [row-1]"),
            ('{"answer":"Wrong","sources":["row-2"]}', "Retrieved records:"),
            ("invalid", "Retrieved records:"),
        ]:
            model = RunnableLambda(lambda prompt: AIMessage(content=raw))
            result = answer("North 12 orders", RowIndex(), model, structured=api.Grounded)
            self.assertIn(expected, result["answer"])

    def test_chroma_reuses_persisted_rows_and_converts_distances(self):
        routes = []

        def handle(req):
            endpoint = req.url.path.split("/")[-1]
            routes.append(endpoint)
            return httpx.Response(200, json={
                "collections": {"id": "collection"}, "count": 5,
                "query": {"ids": [["row-1"]], "documents": [["North"]], "distances": [[0.125]]},
            }[endpoint])

        with httpx.Client(transport=httpx.MockTransport(handle), base_url="http://chroma") as client:
            encoder = Mock()
            encoder.embed_query.return_value = [1, 2]
            index = RowIndex(encoder, api.ChromaStore(client, "model-v1"))
            self.assertEqual(index.search("North")[0][0].cosine, 0.875)
            encoder.embed_documents.assert_not_called()
            self.assertEqual(routes, ["collections", "count", "query"])

    def test_invalid_busy_and_unavailable(self):
        with TestClient(api.app) as client:
            for value in [" ", "x" * 513]:
                self.assertEqual(client.post("/ask", json={"question": value}).status_code, 422)
            with api.lock:
                self.assertEqual(client.post("/ask", json={"question": "North"}).status_code, 429)
            with patch.object(api, "models", side_effect=httpx.ConnectError("offline")):
                self.assertEqual(client.post("/ask", json={"question": "North"}).status_code, 503)
            self.assertFalse(api.lock.locked())

    @unittest.skipUnless(importlib.util.find_spec("langchain_aws"), "Install requirements-bedrock.txt")
    def test_explicit_bedrock_uses_local_retrieval(self):
        import contextlib
        import io
        import json
        import rag
        with patch("langchain_aws.ChatBedrockConverse") as cloud, \
                patch("langchain_ollama.OllamaEmbeddings") as embeddings, \
                patch("sys.argv", ["rag.py", "--bedrock-model", "test-model", "North revenue"]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            embeddings.return_value.embed_documents.return_value = [[1, 0]] * 5
            embeddings.return_value.embed_query.return_value = [1, 0]
            cloud.return_value = RunnableLambda(lambda prompt: AIMessage(content="360 [row-1]"))
            rag.main()
            cloud.assert_called_once_with(model="test-model")
            self.assertEqual(json.loads(output.getvalue())["answer"], "360 [row-1]")

    def test_retrieve_exposes_both_rankings_without_chat(self):
        with TestClient(api.app) as client, patch.object(api, "models", return_value={api.EMBED: "v1"}), \
                patch.object(api, "get_index", return_value=RowIndex()), patch.object(api, "ChatOllama") as chat:
            response = client.post("/retrieve", json={"question": "North 12 orders"})
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["reranked"][0]["source"], "row-1")
            self.assertCountEqual([h["source"] for h in data["baseline"]],
                                  [h["source"] for h in data["reranked"]])
            self.assertFalse(api.lock.locked())
            chat.assert_not_called()
