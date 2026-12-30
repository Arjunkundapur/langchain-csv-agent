import contextlib
import io
import json
import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

from httpx import ConnectError, ReadTimeout
from langgraph.errors import GraphRecursionError

from agent import main


class StubOllamaResponseError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class CliTest(unittest.TestCase):
    def test_schema_lists_columns_without_loading_a_model_backend(self):
        stdout = io.StringIO()
        with patch.dict(sys.modules, {"langchain_ollama": None}), contextlib.redirect_stdout(stdout):
            main(["--schema"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["row_count"], 5)
        self.assertEqual([column["name"] for column in payload["columns"]], ["region", "orders", "revenue"])

    def test_profiles_numeric_column_without_a_model_backend(self):
        stdout = io.StringIO()
        with patch.dict(sys.modules, {"langchain_ollama": None}), contextlib.redirect_stdout(stdout):
            main(["--profile", "revenue"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual((payload["count"], payload["total"], payload["median"]), (4, 1060, 270))

    def test_filters_offline_profiles_and_reports_the_matching_sample(self):
        for value, expected in (("North", (2, 660)), ("north", (0, None))):
            with self.subTest(value=value), contextlib.redirect_stdout(io.StringIO()) as stdout:
                with patch.dict(sys.modules, {"langchain_ollama": None}):
                    main(["--profile", "revenue", "--where", "region", value])
            result = json.loads(stdout.getvalue())
            self.assertEqual((result["matched_rows"], result["total"]), expected)

    def test_offline_filter_requires_a_profile_and_cannot_be_combined_with_grouping(self):
        for options in (["--where", "region", "North"],
                        ["--profile", "revenue", "--where", "region", "North", "--group-by", "region"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(options)
                self.assertEqual(error.exception.code, 2)

    def test_profiles_numeric_column_by_category_without_a_model_backend(self):
        stdout = io.StringIO()
        with patch.dict(sys.modules, {"langchain_ollama": None}), contextlib.redirect_stdout(stdout):
            main(["--profile", "revenue", "--group-by", "region"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["group_column"], "region")
        self.assertEqual(payload["groups"]["North"]["total"], 660)
        self.assertEqual(payload["groups"]["East"]["missing_value_rows"], 1)
        self.assertIsNone(payload["groups"]["East"]["total"])

    def test_prints_group_shares_without_a_model_backend(self):
        stdout = io.StringIO()
        with patch.dict(sys.modules, {"langchain_ollama": None}), contextlib.redirect_stdout(stdout):
            main(["--profile", "revenue", "--share-by", "region"])
        self.assertEqual(json.loads(stdout.getvalue())["groups"][0], {"group": "North", "total": 660, "share": 660 / 1060})

    def test_offline_grouping_requires_a_valid_profile_and_group_column(self):
        for options in (["--share-by", "region"], ["--profile", "revenue", "--share-by", "unknown"], ["--group-by", "region"], ["--profile", "revenue", "--group-by", "unknown"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(options)
                self.assertEqual(error.exception.code, 2)

    def test_offline_profile_rejects_invalid_columns_and_conflicting_modes(self):
        for options in (["--profile", "missing"], ["--profile", "region"],
                        ["--profile", "revenue", "--langfuse"], ["--profile", "revenue", "--schema"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(options)
                self.assertEqual(error.exception.code, 2)

    def test_schema_rejects_tracing_and_questions_require_a_model(self):
        for options in (["--schema", "--langfuse"], ["--schema", "How many rows?"], ["How many rows?"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(options)
                self.assertEqual(error.exception.code, 2)

    def test_rejects_nonpositive_and_nonfinite_timeouts(self):
        for timeout in ("0", "-1", "nan", "inf"):
            with self.subTest(timeout=timeout), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["--model", "local", f"--timeout={timeout}", "How many rows?"])
                self.assertEqual(error.exception.code, 2)

    def test_reports_timeout_without_a_traceback_and_passes_the_limit_to_ollama(self):
        self.check_failure(ReadTimeout("read timed out"), ["--timeout", "17"], 17, "timed out after 17 seconds")

    def test_reports_unreachable_ollama_with_the_default_timeout(self):
        self.check_failure(ConnectError("connection refused"), [], 120, "Start the local server")

    def test_reports_a_missing_model_with_a_local_recovery_command(self):
        self.check_failure(StubOllamaResponseError(404), [], 120, "could not find model 'local'. Use ollama list")

    def test_reports_other_ollama_response_errors(self):
        self.check_failure(StubOllamaResponseError(500), [], 120, "Ollama rejected the request (HTTP 500)")

    def test_reports_a_tool_call_loop_exhausting_the_step_limit(self):
        self.check_failure(GraphRecursionError("step limit"), [], 120, "reached its tool-call limit")

    def test_langfuse_is_opt_in_and_flushes_after_invocation(self):
        ollama_backend = types.ModuleType("langchain_ollama")
        ollama_backend.ChatOllama = Mock()
        ollama = types.ModuleType("ollama")
        ollama.ResponseError = StubOllamaResponseError
        langfuse = types.ModuleType("langfuse")
        langfuse.get_client = Mock()
        integration = types.ModuleType("langfuse.langchain")
        integration.CallbackHandler = Mock()
        modules = {
            "langchain_ollama": ollama_backend, "ollama": ollama,
            "langfuse": langfuse, "langfuse.langchain": integration,
        }
        keys = {"LANGFUSE_PUBLIC_KEY": "test-public", "LANGFUSE_SECRET_KEY": "test-secret"}
        stdout = io.StringIO()
        with (
            patch.dict(sys.modules, modules), patch.dict(os.environ, keys),
            patch("agent.build_workflow") as build_workflow, contextlib.redirect_stdout(stdout),
        ):
            invoke = build_workflow.return_value.invoke
            invoke.return_value = {
                "answer": "Five rows.",
                "tools_used": [{"name": "row_count", "status": "success"}],
            }
            main(["--model", "local", "How many rows?"])
            self.assertNotIn("callbacks", invoke.call_args.kwargs["config"])
            langfuse.get_client.assert_not_called()

            main(["--model", "local", "--langfuse", "How many rows?"])
            self.assertEqual(invoke.call_args.kwargs["config"]["callbacks"], [integration.CallbackHandler.return_value])
            langfuse.get_client.return_value.flush.assert_called_once_with()
            main(["--model", "local", "--json", "How many rows?"])
            with contextlib.redirect_stderr(io.StringIO()) as warning:
                integration.CallbackHandler.side_effect = RuntimeError("internal details")
                main(["--model", "local", "--langfuse", "--json", "How many rows?"])
            self.assertNotIn("callbacks", invoke.call_args.kwargs["config"])
            self.assertIn("Could not initialize Langfuse tracing", warning.getvalue())
            self.assertNotIn("internal details", warning.getvalue())
            langfuse.get_client.return_value.flush.assert_called_once_with()
        plain, traced, structured, fallback = stdout.getvalue().splitlines()
        self.assertEqual((plain, traced), ("Five rows.", "Five rows."))
        self.assertEqual(json.loads(structured), invoke.return_value)
        self.assertEqual(json.loads(fallback), invoke.return_value)

    def check_failure(self, exception, options, timeout, expected):
        model = types.ModuleType("langchain_ollama")
        model.ChatOllama = Mock()
        ollama = types.ModuleType("ollama")
        ollama.ResponseError = StubOllamaResponseError
        diagnostics = io.StringIO()
        with (
            patch.dict(sys.modules, {"langchain_ollama": model, "ollama": ollama}),
            patch("agent.build_workflow") as build_workflow,
            contextlib.redirect_stderr(diagnostics),
        ):
            build_workflow.return_value.invoke.side_effect = exception
            with self.assertRaises(SystemExit) as error:
                main(["--model", "local", *options, "How many rows?"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn(expected, diagnostics.getvalue())
        self.assertNotIn("Traceback", diagnostics.getvalue())
        model.ChatOllama.assert_called_once_with(
            model="local", temperature=0, client_kwargs={"timeout": timeout},
        )
