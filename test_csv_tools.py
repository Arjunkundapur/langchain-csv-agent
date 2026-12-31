import unittest
from unittest.mock import patch

from csv_tools import duplicate_rows, missing_patterns, paired_ratio, category_counts, describe_columns, grouped_numeric_summary, missing_values, numeric_correlation, numeric_summary, row_count


class CsvToolsTest(unittest.TestCase):
    def test_describes_types_and_missing_counts_in_header_order(self):
        self.assertEqual(describe_columns(), {"row_count": 5, "columns": [
            {"name": "region", "type": "text", "populated": 5, "missing": 0},
            {"name": "orders", "type": "numeric", "populated": 4, "missing": 1},
            {"name": "revenue", "type": "numeric", "populated": 4, "missing": 1},
        ]})

    def test_row_count(self):
        self.assertEqual(row_count(), 5)

    def test_grouped_numeric_summary_keeps_empty_groups_and_excludes_missing_keys(self):
        revenue = grouped_numeric_summary("region", "revenue")
        self.assertEqual(revenue["groups"]["North"], {
            "count": 2, "total": 660, "min": 300, "max": 360, "mean": 330, "median": 330, "missing_value_rows": 0,
        })
        self.assertEqual(revenue["groups"]["East"], {
            "count": 0, "total": None, "min": None, "max": None, "mean": None, "median": None, "missing_value_rows": 1,
        })
        self.assertEqual(grouped_numeric_summary("orders", "revenue")["missing_group_rows"], 1)
        self.assertIn("error", grouped_numeric_summary("region", "region"))
        self.assertIn("error", grouped_numeric_summary("unknown", "revenue"))

    def test_grouped_coverage_distinguishes_blank_values_from_blank_group_keys(self):
        rows = [
            {"region": "North", "revenue": "0"},
            {"region": "North", "revenue": " "},
            {"region": "", "revenue": ""},
        ]
        with patch("csv_tools._read_sample", return_value=(["region", "revenue"], rows)):
            summary = grouped_numeric_summary("region", "revenue")
        self.assertEqual(summary["groups"]["North"], {
            "count": 1, "total": 0, "min": 0, "max": 0, "mean": 0, "median": 0, "missing_value_rows": 1,
        })
        self.assertEqual(summary["missing_group_rows"], 1)

    def test_category_counts_include_each_region_and_report_blanks_separately(self):
        self.assertEqual(
            category_counts("region"),
            {"column": "region", "counts": {"East": 1, "North": 2, "South": 1, "West": 1}, "missing": 0},
        )
        orders = category_counts("orders")
        self.assertEqual(orders["missing"], 1)
        self.assertEqual(sum(orders["counts"].values()), 4)
        self.assertIn("error", category_counts("unknown"))

    def test_missing_values(self):
        self.assertEqual(missing_values(), {"region": 0, "orders": 1, "revenue": 1})

    def test_aggregates_exclude_blanks(self):
        self.assertEqual(numeric_summary("revenue"), {
            "count": 4, "total": 1060, "min": 160, "max": 360, "mean": 265, "median": 270,
        })

    def test_unknown_and_nonnumeric_columns_return_errors(self):
        self.assertIn("error", numeric_summary("missing"))
        self.assertIn("error", numeric_summary("region"))

    def test_numeric_summary_filters_exact_values_and_distinguishes_blank_values_from_no_matches(self):
        north = numeric_summary("revenue", filter_column="region", filter_value=" North ")
        self.assertEqual(north, {
            "count": 2, "total": 660, "min": 300, "max": 360, "mean": 330, "median": 330,
            "filter": {"column": "region", "value": "North"}, "matched_rows": 2,
        })
        east = numeric_summary("revenue", filter_column="region", filter_value="East")
        self.assertEqual((east["matched_rows"], east["count"], east["total"]), (1, 0, None))
        unmatched = numeric_summary("revenue", filter_column="region", filter_value="north")
        self.assertEqual((unmatched["matched_rows"], unmatched["count"]), (0, 0))
        self.assertEqual(numeric_summary("revenue", filter_column="orders", filter_value="")["total"], 240)

    def test_numeric_summary_rejects_incomplete_and_unknown_filters(self):
        self.assertIn("error", numeric_summary("revenue", filter_column="region"))
        self.assertIn("error", numeric_summary("revenue", filter_value="North"))
        self.assertIn("error", numeric_summary("revenue", filter_column="unknown", filter_value="North"))

    def test_values_and_totals_beyond_float_range_return_errors(self):
        for values in (["1e400"], ["9e999999", "9e999999"], ["1e308", "1e308"], ["-1e308", "-1e308"]):
            rows = [{"g": "a", "x": value} for value in values]
            with self.subTest(values=values), patch("csv_tools._read_sample", return_value=(["g", "x"], rows)):
                self.assertIn("error", numeric_summary("x"))
                self.assertIn("error", grouped_numeric_summary("g", "x"))
        with patch("csv_tools._read_sample", return_value=(["x"], [{"x": "9e999999"}] * 2)):
            self.assertIn("error", paired_ratio("x", "x"))

    def test_correlation_uses_only_complete_numeric_pairs(self):
        result = numeric_correlation("orders", "revenue")
        self.assertEqual((result["paired_rows"], result["missing_pair_rows"]), (3, 2))
        self.assertGreater(result["pearson_r"], 0.95)
        self.assertLess(result["pearson_r"], 1.0)
        self.assertIn("error", numeric_correlation("orders", "region"))

    def test_correlation_is_unavailable_for_constant_or_insufficient_data(self):
        rows = [{"x": "1", "y": "2"}, {"x": "1", "y": "3"}]
        with patch("csv_tools._read_sample", return_value=(["x", "y"], rows)):
            correlation = numeric_correlation("x", "y")
        self.assertEqual(correlation["paired_rows"], 2)
        self.assertIsNone(correlation["pearson_r"])
        with patch("csv_tools._read_sample", return_value=(["x", "y"], rows[:1])):
            self.assertIsNone(numeric_correlation("x", "y")["pearson_r"])

    def test_duplicates_count_excess_rows_and_keep_distinct_case(self):
        rows = [{"a": x, "b": "1"} for x in ("A", " A ", "a", "A")]
        with patch("csv_tools._read_sample", return_value=(["a", "b"], rows)):
            self.assertEqual(duplicate_rows(), {"distinct_rows": 2, "extra_rows": 2,
                                                "duplicate_groups": [[1, 2, 4]]})

    def test_joint_missing_patterns_count_rows_once(self):
        rows = [{}, {"b": " "}, {"a": "0"}, {"a": "1", "b": "2"}]
        with patch("csv_tools._read_sample", return_value=(["a", "b"], rows)):
            self.assertEqual(missing_patterns(), {"complete_rows": 1, "incomplete_rows": 3,
                "patterns": [{"columns": ["a", "b"], "rows": 2}, {"columns": ["b"], "rows": 1}]})

    def test_ratio_of_totals_excludes_unpaired_and_handles_zero_denominator(self):
        self.assertEqual(paired_ratio("revenue", "orders"),
                         {"ratio": 820 / 30, "paired_rows": 3, "missing_pair_rows": 2})
        self.assertIn("error", paired_ratio("region", "orders"))
        self.assertIn("error", paired_ratio("unknown", "orders"))
        with patch("csv_tools._read_sample", return_value=(["x","y"], [{"x":"1","y":"0"}])):
            self.assertIsNone(paired_ratio("x", "y")["ratio"])


class ComparisonTest(unittest.TestCase):
    def test_category_ratios_keep_unpaired_groups_and_zero_denominators(self):
        from csv_tools import grouped_ratio
        groups = grouped_ratio("region", "revenue", "orders")["groups"]
        self.assertEqual(groups["North"]["ratio"], 30)
        self.assertIsNone(groups["East"]["ratio"])
        with patch("csv_tools._read_sample", return_value=(["g","x","y"], [{"g":"A","x":"2","y":"0"}])):
            self.assertIsNone(grouped_ratio("g","x","y")["groups"]["A"]["ratio"])

    def test_group_missingness_has_per_group_denominators(self):
        from csv_tools import grouped_missing
        rows = [{"g":"A","x":" "},{"g":"A","x":"0"},{"g":"B"},{}]
        with patch("csv_tools._read_sample", return_value=(["g","x"],rows)):
            result = grouped_missing("g","x")
            self.assertEqual(result["groups"]["A"]["fraction"], 0.5)
            self.assertEqual(result["groups"]["B"]["fraction"], 1)
            self.assertEqual(result["missing_group_rows"], 1)

    def test_ranking_includes_cutoff_ties_and_original_row_ids(self):
        from csv_tools import top_rows
        rows = [{"x":x} for x in ("2", "", "10", "2.0", "-1")]
        with patch("csv_tools._read_sample", return_value=(["x"],rows)):
            result = top_rows("x", 2)
            self.assertEqual([r["source"] for r in result["rows"]], ["row-3","row-1","row-4"])
            self.assertEqual(result["missing"], 1)
            self.assertIn("error", top_rows("x", 0))

    def test_quartiles_interpolate_and_handle_sparse_and_text_columns(self):
        from csv_tools import quartiles
        self.assertEqual(quartiles("revenue"), {"count":4,"q1":220,"median":270,"q3":315,"iqr":95})
        self.assertIn("error", quartiles("region"))
        with patch("csv_tools._read_sample", return_value=(["x"], [{"x":"2"}])):
            self.assertIsNone(quartiles("x")["iqr"])

    def test_outliers_use_strict_fences_and_preserve_row_ids(self):
        from csv_tools import outlier_rows
        rows = [{"x": x} for x in ("1", "1", "", "1", "1", "100")]
        with patch("csv_tools._read_sample", return_value=(["x"], rows)):
            self.assertEqual(outlier_rows("x")["outliers"], [{"source": "row-6", "value": 100.0}])
        with patch("csv_tools._read_sample", return_value=(["x"], [{"x":"1"}])):
            self.assertIsNone(outlier_rows("x")["fences"])
        self.assertIn("error", outlier_rows("region"))

    def test_grouped_share_ranks_groups_and_keeps_groups_without_values(self):
        from csv_tools import grouped_share
        result = grouped_share("region", "revenue")
        self.assertEqual(result["total"], 1060)
        self.assertEqual([g["group"] for g in result["groups"]], ["North", "West", "South", "East"])
        self.assertAlmostEqual(result["groups"][0]["share"], 660 / 1060)
        self.assertAlmostEqual(sum(g["share"] or 0 for g in result["groups"]), 1)
        self.assertEqual(result["groups"][-1], {"group": "East", "total": None, "share": None})
        self.assertEqual((result["missing_value_rows"], result["missing_group_rows"]), (1, 0))
        self.assertIn("error", grouped_share("region", "region"))
        self.assertIn("error", grouped_share("unknown", "revenue"))

    def test_grouped_share_is_unavailable_without_a_meaningful_whole(self):
        from csv_tools import grouped_share

        def share(*pairs):
            rows = [{"g": g, "x": x} for g, x in pairs]
            with patch("csv_tools._read_sample", return_value=(["g", "x"], rows)):
                return grouped_share("g", "x")

        for pairs in ([("a", "5"), ("b", "-2")], [("a", "0"), ("b", "0")], [("a", "")]):
            with self.subTest(pairs=pairs):
                self.assertTrue(all(g["share"] is None for g in share(*pairs)["groups"]))
        self.assertIsNone(share(("a", ""))["total"])
        self.assertEqual(share()["groups"], [])

        partial = share(("a", "3"), ("a", "-1"), ("b", "2"), ("", "9"), ("c", "0"))
        self.assertEqual([(g["group"], g["share"]) for g in partial["groups"]], [("a", 0.5), ("b", 0.5), ("c", 0)])
        self.assertEqual((partial["total"], partial["missing_group_rows"]), (4, 1))
        self.assertIn("error", share(("a", "1e308"), ("b", "1e308")))
