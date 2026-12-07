import unittest

from csv_tools import missing_values, numeric_summary, row_count


class CsvToolsTest(unittest.TestCase):
    def test_row_count(self):
        self.assertEqual(row_count(), 5)

    def test_missing_values(self):
        self.assertEqual(missing_values(), {"region": 0, "orders": 1, "revenue": 1})

    def test_aggregates_exclude_blanks(self):
        self.assertEqual(numeric_summary("revenue"), {"count": 4, "min": 160, "max": 360, "mean": 265})

    def test_unknown_and_nonnumeric_columns_return_errors(self):
        self.assertIn("error", numeric_summary("missing"))
        self.assertIn("error", numeric_summary("region"))
