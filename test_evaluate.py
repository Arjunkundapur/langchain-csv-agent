import contextlib
import io
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from csv_tools import CSV_TOOLS
from evaluate import CASES, evaluate_case, main, matches, replay_model, states


class EvaluationTest(unittest.TestCase):
    def test_replay_mode_runs_the_real_graph_and_reports_json(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main([]), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual((report["mode"], report["passed"], report["total"]), ("replay", len(CASES), len(CASES)))

    def test_every_tool_has_a_case(self):
        self.assertEqual({case.tool for case in CASES}, {tool.__name__ for tool in CSV_TOOLS})

    def test_nested_facts_ignore_extra_keys_but_not_absent_or_wrong_ones(self):
        actual = {"groups": {"North": {"total": 660, "count": 2}}}
        self.assertTrue(matches(actual, {"groups": {"North": {"total": 660}}}))
        self.assertFalse(matches(actual, {"groups": {"North": {"total": 661}}}))
        self.assertFalse(matches(actual, {"groups": {"East": None}}))

    def test_marks_wrong_observed_values_as_failures(self):
        case = replace(CASES[0], expected=999)
        self.assertEqual(evaluate_case(case, replay_model(case)), {
            "case": "row-count", "passed": False, "reason": "unexpected_tool_result",
        })

    def test_fails_a_reply_that_misstates_a_correct_tool_result(self):
        case = next(case for case in CASES if case.name == "filtered-total")
        self.assertEqual(evaluate_case(replace(case, answer=661), replay_model(case)), {
            "case": "filtered-total", "passed": False, "reason": "answer_missing_fact",
            "answer": "The tool call completed. Answer: 660",
        })
        self.assertTrue(states("The total is $1,060.00.", 1060))
        self.assertFalse(states("The total is 10600.", 1060))

    def test_rejects_a_missing_expected_call_and_exits_nonzero(self):
        case = CASES[0]
        other_model = replay_model(CASES[1])
        self.assertEqual(evaluate_case(case, other_model), {
            "case": "row-count", "passed": False, "reason": "expected_tool_call_missing",
            "calls": [{"name": "missing_values", "args": {}}],
        })
        with patch("evaluate.CASES", (replace(case, expected=999),)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--case", "row-count"]), 1)

    def test_times_failed_cases_and_identifies_slowest(self):
        with patch("evaluate.CASES", (CASES[0], replace(CASES[1], expected=999))), \
                patch("evaluate.perf_counter", side_effect=[1, 1.01, 2, 2.25]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([]), 1)
        report = json.loads(out.getvalue())
        self.assertEqual(report["slowest_case"], CASES[1].name)
        self.assertEqual([c["elapsed_ms"] for c in report["cases"]], [10, 250])
