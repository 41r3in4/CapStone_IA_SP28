"""Kiểm thử trên dữ liệu nhỏ, không cần NPZ của nhóm."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.baselines import b1_retraining as b1
from src.preprocessing.temporal_split import temporal_split


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        months = [f"2020-{n:02d}" for n in range(1, 9)]
        periods = ["2019-01to2019-12", *months]
        self.rows = [
            dict(sample_id=f"{m}-{label}", label=label, month=m, timestamp=m, dataset="demo",
                 source_row_index=2*i+label, sha256="")
            for i, m in enumerate(periods) for label in (0, 1)
        ]
        _, _, self.plans, _ = temporal_split(
            self.rows, train_start="2019-01", train_end="2019-12", test_end="2020-08")
        self.months = months
        self.indices = {"train.csv": np.arange(2)}
        for n, p in enumerate(self.plans, 1):
            self.indices[p["test_file"]] = np.arange(n*2, n*2+2)

    def test_reject_current_month(self):
        self.plans[2]["methods"]["B1_monthly"]["train_files"].append("test/2020-03.csv")
        with self.assertRaises(ValueError):
            b1.check_schedule(self.plans, self.months)

    def test_reject_wrong_refit(self):
        self.plans[1]["methods"]["B1_6monthly"]["refit_before_test"] = True
        with self.assertRaises(ValueError):
            b1.check_schedule(self.plans, self.months)

    def test_reject_changed_frozen_history(self):
        self.plans[5]["methods"]["B1_6monthly"]["train_files"].append("test/2020-01.csv")
        with self.assertRaises(ValueError):
            b1.check_schedule(self.plans, self.months)

    def test_schedule_and_fit_inputs(self):
        b1.check_schedule(self.plans, self.months)
        y = np.array([row["label"] for row in self.rows])
        X = np.column_stack([y, 1-y]).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(dataset="demo", seed=42, epochs=1, output=Path(temp))
            for method, step in b1.METHODS.items():
                for name in ("svm", "mlp"):
                    with self.subTest(method=method, model=name), patch.object(
                            b1, "fit_once", wraps=b1.fit_once) as fit:
                        results, history, totals = b1.evaluate(
                            args, name, method, self.plans, self.indices, self.rows, X, y, [], {})
                        refits = list(range(0, 8, step))
                        self.assertEqual(fit.call_count, len(refits))
                        for call, offset in zip(fit.call_args_list, refits, strict=True):
                            np.testing.assert_array_equal(call.args[3], np.arange(2*(offset+1)))
                        self.assertEqual([r["window"] for r in history], [self.months[i] for i in refits])
                        self.assertEqual(len(results), 8)
                        self.assertEqual(totals["new_labels"], 14 if step == 1 else 12)
                        self.assertEqual(totals["labels_received"], 16)
                        self.assertEqual(totals["refit_count"], len(refits)-1)
                        self.assertIsNone(totals["aut_f1_24"])
                        self.assertEqual(results[0]["new_labels"], 0)
                        if step == 6:
                            self.assertEqual(results[5]["train_samples"], 2)
                            self.assertEqual(results[6]["new_labels"], 12)
                            self.assertEqual(results[7]["update_s"], 0)
                        path = args.output / f"predictions_{method.lower()}_{name}.csv"
                        with path.open(encoding="utf-8", newline="") as stream:
                            ids = [r["sample_id"] for r in csv.DictReader(stream)]
                        self.assertEqual(ids, [r["sample_id"] for r in self.rows[2:]])


if __name__ == "__main__":
    unittest.main()
