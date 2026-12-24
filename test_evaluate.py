import contextlib
import io
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from evaluate import CASES, evaluate_case, main, replay_model


class EvaluationTest(unittest.TestCase):
    def test_replay_mode_runs_the_real_graph_and_reports_json(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main([]), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual((report["mode"], report["passed"], report["total"]), ("replay", 4, 4))

    def test_marks_wrong_observed_values_as_failures(self):
        case = replace(CASES[0], expected=999)
        self.assertEqual(evaluate_case(case, replay_model(case)), {
            "case": "row-count", "passed": False, "reason": "unexpected_tool_result",
        })

    def test_rejects_a_missing_expected_call_and_exits_nonzero(self):
        case = CASES[0]
        other_model = replay_model(CASES[1])
        self.assertEqual(evaluate_case(case, other_model)["reason"], "expected_tool_call_missing")
        with patch("evaluate.CASES", (replace(case, expected=999),)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--case", "row-count"]), 1)
