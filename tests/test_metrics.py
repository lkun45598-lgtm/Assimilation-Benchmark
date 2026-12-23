"""Hand-computable checks for the spatial and independent-trajectory reductions."""

import unittest

import numpy as np

from assimilation_benchmark.metrics import field_scores, improvement
from assimilation_benchmark.suite_report import compare, coverage


class FieldTests(unittest.TestCase):
    def test_area_weights_and_masks(self):
        members = [[1, 2, 100], [3, 6, 200]]
        regions = {"all": True, "first": [1, 0, 0], "empty": [0, 0, 1]}
        all_cells, first, empty = field_scores(
            "h", members, [1, 2, 0], regions, weights=[1, 3, 0]
        )
        self.assertEqual(all_cells["count"], 2)
        self.assertAlmostEqual(all_cells["rmse"], np.sqrt(13 / 4))
        self.assertAlmostEqual(all_cells["relative_error"], 1)
        self.assertAlmostEqual(all_cells["spread"], np.sqrt(26 / 4))
        self.assertAlmostEqual(all_cells["crps"], 0.875)
        self.assertEqual(first["rmse"], 1)
        self.assertEqual(empty["count"], 0)
        for metric in ("rmse", "relative_error", "spread", "crps"):
            self.assertIsNone(empty[metric])

    def test_point_and_undefined_ratios(self):
        (point,) = field_scores("u", [[2, 2]], [0, 0])
        self.assertEqual(point["rmse"], 2)
        for key in ("spread", "crps", "relative_error"):
            self.assertIsNone(point[key])
        self.assertIsNone(improvement(1, 0))
        self.assertEqual(improvement(2, 1), -100)
        with self.assertRaises(ValueError):
            list(field_scores("u", [[1, 2]], [1, 2], weights=[1, -1]))
        with self.assertRaises(ValueError):
            list(field_scores("u", [[1, 2]], [1]))


class PairTests(unittest.TestCase):
    def setUp(self):
        self.jobs, self.scores = [], []
        # A has two windows. B has one. Their independent weights must be equal.
        for sample, base, model in (("A1", 2, 1), ("A2", 6, 3), ("B1", 8, 9)):
            for m, value in (("free", base), ("model", model)):
                job = dict(
                    run="r",
                    method=m,
                    sample_id=sample,
                    parent_id=sample[0],
                    dataset_name="d",
                    dataset_version="1",
                    system="P",
                    metrics_version="1",
                    scenario="fixed",
                    split="test",
                    task="cycle",
                    status="scored",
                )
                self.jobs.append(job)
                for frame in (1, 2):
                    r = dict(
                        job,
                        task="T2",
                        time=frame,
                        frame=frame,
                        origin="",
                        control=str(m == "free"),
                    )
                    self.scores.extend(
                        [
                            dict(r, stage="background", rmse=base),
                            dict(r, stage="analysis", rmse=value),
                        ]
                    )

    def model(self):
        _, rows = compare(self.jobs, self.scores)
        return next(r for r in rows if r["stage"] == "analysis" and r["method"] == "model")

    def test_equal_parent_weight_and_ratio_of_means(self):
        row = self.model()
        self.assertEqual(row["parents"], 2)
        self.assertEqual(row["wins"], 1)
        self.assertAlmostEqual(row["difference_se"], 1.5)
        self.assertEqual(row["baseline"], 6)
        self.assertEqual(row["value"], 5.5)
        self.assertAlmostEqual(row["improvement_pct"], 100 / 12)
        self.assertAlmostEqual(row["update_pct"], 100 / 12)

    def test_failed_window_and_unmatched_frames(self):
        self.jobs[1]["status"] = "failed"
        self.scores = self.scores[:4] + self.scores[8:]
        row = self.model()
        self.assertEqual(row["parents"], 1)
        self.assertAlmostEqual(row["improvement_pct"], -12.5)
        counts = list(coverage(self.jobs))[1]
        self.assertEqual(
            (counts["completed"], counts["planned"], counts["failed"]), (1, 2, 1)
        )
        self.scores.pop()
        self.assertFalse(
            any(r["stage"] == "analysis" for r in compare(self.jobs, self.scores)[1])
        )

    def test_repeat_seed_and_policy_mismatch(self):
        self.jobs.extend(
            [dict(j, run="second") for j in self.jobs if j["method"] == "model"]
        )
        self.scores.extend(
            [
                dict(r, run="second", rmse=r["rmse"] + 2)
                for r in self.scores
                if r["method"] == "model"
            ]
        )
        self.assertEqual(self.model()["value"], 6.5)
        for r in self.scores:
            r["access"] = "mean" if r["method"] == "model" else "ensemble"
        self.assertIsNone(self.model()["improvement_pct"])

    def test_no_silent_window_loss_when_every_method_failed(self):
        for j in self.jobs[:2]:
            j["status"] = "failed"
        self.scores = self.scores[8:]
        self.assertEqual(self.model()["parents"], 1)
