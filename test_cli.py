import contextlib
import io
import sys
import types
import unittest
from unittest.mock import Mock, patch

from httpx import ConnectError, ReadTimeout

from agent import main


class CliTest(unittest.TestCase):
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

    def check_failure(self, exception, options, timeout, expected):
        model = types.ModuleType("langchain_ollama")
        model.ChatOllama = Mock()
        diagnostics = io.StringIO()
        with (
            patch.dict(sys.modules, {"langchain_ollama": model}),
            patch("agent.build_agent") as build_agent,
            contextlib.redirect_stderr(diagnostics),
        ):
            build_agent.return_value.invoke.side_effect = exception
            with self.assertRaises(SystemExit) as error:
                main(["--model", "local", *options, "How many rows?"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn(expected, diagnostics.getvalue())
        self.assertNotIn("Traceback", diagnostics.getvalue())
        model.ChatOllama.assert_called_once_with(
            model="local", temperature=0, client_kwargs={"timeout": timeout},
        )
