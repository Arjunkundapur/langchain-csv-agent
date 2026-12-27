import math
import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from evaluate_retrieval import evaluate, metrics
from rag import RowIndex, answer


class RetrievalTests(unittest.TestCase):
    def test_dense_search_reranks_only_shortlist_and_reuses_embeddings(self):
        encoder = Mock()
        encoder.embed_documents.return_value = [[10, 0], [3, 1], [0, 2], [0, 1], [0, 1]]
        encoder.embed_query.return_value = [2, 0]
        index = RowIndex(encoder)
        before, after = index.search("South revenue", candidates=2)
        self.assertEqual([h.source for h in before], ["row-1", "row-2"])
        self.assertEqual([h.source for h in after], ["row-2", "row-1"])
        self.assertEqual(before[0].cosine, 1)
        self.assertEqual(index.search("East", candidates=1)[1][0].source, "row-1")
        encoder.embed_documents.assert_called_once()
        self.assertEqual(encoder.embed_query.call_count, 2)

    def test_invalid_embeddings(self):
        encoder = Mock()
        for bad in ([], [[0]], [[math.nan]], [[1], [2, 3]]):
            encoder.embed_documents.return_value = bad
            with self.assertRaises(ValueError):
                RowIndex(encoder)
        encoder.embed_documents.return_value = [[1]] * 5
        encoder.embed_query.return_value = [1, 2]
        with self.assertRaises(ValueError):
            RowIndex(encoder).search("North")

    def test_generation_uses_only_retrieved_records(self):
        def generate(prompt):
            self.assertIn("[row-3] region: East; orders: 6; revenue: missing", prompt.to_string())
            self.assertNotIn("North", prompt.to_string())
            return AIMessage(content="East has missing revenue [row-3].")

        result = answer("East revenue", RowIndex(), RunnableLambda(generate), k=1)
        self.assertEqual(result["sources"][0]["source"], "row-3")
        self.assertIn("[row-3]", result["answer"])

    def test_unknown_terms_skip_generation(self):
        self.assertEqual(answer("xyzzy", RowIndex(), None)["sources"], [])
        with self.assertRaises(ValueError):
            RowIndex().search(" ")

    def test_metrics_credit_position_and_partial_recall(self):
        result = metrics(["x", "a", "b"], {"a", "b"})
        self.assertEqual(result["recall@2"], 0.5)
        self.assertEqual(result["mrr@2"], 0.5)
        self.assertAlmostEqual(result["ndcg@2"], 1 / (1 + math.log2(3)))
        self.assertFalse(any(metrics([], {"a"}).values()))

    def test_offline_retrieval_regression(self):
        report = evaluate(RowIndex())
        self.assertEqual(report["summary"]["reranked"]["recall@2"], 1)
        self.assertGreaterEqual(report["summary"]["reranked"]["mrr@2"],
                                report["summary"]["baseline"]["mrr@2"])

    def test_unusable_citations_fall_back_to_actual_records(self):
        for text in ("[row-3]", "Unknown [row-99]", "No source"):
            with self.subTest(text=text):
                model = RunnableLambda(lambda prompt: AIMessage(content=text))
                result = answer("East revenue", RowIndex(), model, k=1)
                self.assertIn("Retrieved records:", result["answer"])
                self.assertIn("[row-3] region: East", result["answer"])
                self.assertNotIn("row-99", result["answer"])

    def test_dense_neighbors_without_evidence_do_not_reach_the_model(self):
        encoder = Mock()
        encoder.embed_documents.return_value = [[1, 0]] * 5
        encoder.embed_query.return_value = [1, 0]
        index = RowIndex(encoder)
        for question in ("s", "!!!", "What is the weather?", "northern", "999"):
            with self.subTest(question=question):
                self.assertTrue(index.search(question)[0])
                self.assertEqual(answer(question, index, None),
                                 {"answer": "No matching records.", "sources": []})

    def test_dense_generation_accepts_case_insensitive_anchors_aliases_and_numbers(self):
        encoder = Mock()
        encoder.embed_documents.return_value = [[1, 0]] * 5
        encoder.embed_query.return_value = [1, 0]
        index = RowIndex(encoder)
        model = RunnableLambda(lambda prompt: AIMessage(content="Revenue was 360 [row-1]"))
        for question in ("NORTH", "Sales?", "360"):
            with self.subTest(question=question):
                self.assertIn("[row-1]", answer(question, index, model)["answer"])

    def test_numeric_claims_must_appear_in_cited_rows(self):
        for value in ("300", "36", "1", "-360", "360.5", "360%", "3600"):
            model = RunnableLambda(lambda prompt: AIMessage(content=f"Revenue was {value} [row-1]"))
            result = answer("North revenue", RowIndex(), model)
            self.assertIn("Retrieved records:", result["answer"], value)

    def test_case_regressions_are_visible_even_when_average_passes(self):
        index = RowIndex()
        search = index.search
        def degrade_one(question):
            before, after = search(question)
            if question == "Which region earned 160?":
                after[:2] = reversed(after[:2])
            return before, after
        index.search = degrade_one
        report = evaluate(index)
        self.assertGreater(report["summary"]["reranked"]["mrr@2"], 0.9)
        self.assertIn("Which region earned 160?", report["regressions"])

    def test_order_lookup_does_not_use_revenue_as_order_count(self):
        for question in ("Which region had 360 orders?", "Show 999 orders"):
            self.assertEqual(answer(question, RowIndex(), None)["sources"], [])
        model = RunnableLambda(lambda prompt: AIMessage(content="South [row-2]"))
        self.assertEqual(answer("Who had 8 orders?", RowIndex(), model)["answer"], "South [row-2]")

    def test_region_in_answer_must_be_in_citations(self):
        model = RunnableLambda(lambda prompt: AIMessage(content="North earned 160 [row-2]"))
        self.assertIn("Retrieved records:", answer("South revenue", RowIndex(), model)["answer"])

    def test_abstention_benchmark_reports_false_matches(self):
        from unittest.mock import patch
        with patch("evaluate_retrieval.NEGATIVES", ["xyzzy", "South revenue"]):
            self.assertEqual(evaluate(RowIndex())["abstention"],
                             {"total": 2, "false_matches": ["South revenue"]})

    def test_offline_rankings_need_no_backend(self):
        import contextlib
        import io
        import json
        import sys
        from unittest.mock import patch
        import rag
        with patch.dict(sys.modules, {"langchain_ollama": None}), \
                patch("sys.argv", ["rag.py", "--offline", "South revenue"]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            rag.main()
        self.assertEqual(json.loads(output.getvalue())["reranked"][0]["source"], "row-2")
