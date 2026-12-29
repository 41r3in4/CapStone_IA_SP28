import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.random_split import matched_v2
from src.config import load_config
from src.datasets.drebin import clean_v2
from src.preprocessing.temporal_split import split_v2


class ProtocolV2(unittest.TestCase):
    def test_calendar_and_isolation(self):
        for dataset, year, count in [("D1",2012,66), ("D2",2019,18)]:
            dates = pd.date_range(f"{year}-12-01", periods=count+7, freq="MS").repeat(100)
            df = pd.DataFrame(dict(timestamp=dates, sample_id=np.arange(len(dates)),
                                   y_true=np.arange(len(dates)) % 2))
            cfg = load_config("dataset")[dataset]
            s = split_v2(df, cfg, 42)
            self.assertEqual(len(s.test_windows), count)
            self.assertEqual(s.test_windows[0][1], f"{year+1}-07")
            self.assertEqual(len(s.calibration_indices),20)
            self.assertEqual(len(s.train_indices),80)
            self.assertTrue((s.train_indices < 100).all())
            train, test = matched_v2(s, df.y_true.to_numpy(), 42)
            self.assertEqual(len(train),80)
            self.assertFalse(set(train) & set(test))
            self.assertEqual(set(train) | set(test), set(s.train_indices).union(
                *(set(ix) for _,_,ix in s.test_windows)))
            for _,_,ix in s.monitoring_windows:
                self.assertEqual(len(ix),10)
            with self.assertRaises(ValueError):
                split_v2(df.iloc[:-100],cfg,42)

    def test_global_duplicate_with_changed_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"family_idx.json").write_text(json.dumps({"benign":0, "bad":1}))
            for i in range(13):
                period = f"2020-{i:02}" if i else "2019-01to2019-12"
                np.savez(root/f"{period}_selected.npz", X_train=np.array([[1,0],[0,i+1]]),
                         y_train=np.array([int(i>0),0]), y_mal_family=np.array(["bad"] if i else [],dtype="U3"))
            X, df = clean_v2(root,2019,2020,root/"audit")
            self.assertEqual(X.shape,(14,2))
            self.assertEqual(df.y_true.sum(),0)
            self.assertEqual(df.period.iloc[0],"2019")

    def test_constant_bootstrap(self):
        from src.evaluation.aut import stationary_gap_ci
        np.testing.assert_allclose(stationary_gap_ci(.8,[.5]*18,42),[.3,.3])

    def test_isolation_failures(self):
        from src.evaluation.tesseract_protocol import validate_tesseract_constraints, TesseractViolationError
        def frame(month, sid):
            return pd.DataFrame(dict(timestamp=[month+"-01"],sample_id=[sid],y_true=[0]))
        train = frame("2019-12",1)
        windows = [(1,"2020-02",frame("2020-02",3)),(2,"2020-03",frame("2020-03",4))]
        for extras in [dict(calibration_df=frame("2019-12",2),
                            validation_windows=[(1,"2020-01",frame("2020-01",2))]),
                       dict(monitoring_windows=[(1,"2020-02",frame("2020-03",5))]),
                       dict(X_train=np.array([[0]]), X_test_windows=[np.array([[1]])]*2)]:
            with self.assertRaises(TesseractViolationError):
                validate_tesseract_constraints(train,windows,target_malware_ratio=None,fail_fast=True,**extras)

    def test_fractional_labels_rejected(self):
        from src.evaluation.metrics import compute_binary_classification_metrics
        with self.assertRaises(ValueError):
            compute_binary_classification_metrics([0,1],[0.7,1])

    def test_prediction_contract(self):
        from src.evaluation.schema import validate_prediction_dataframe
        row = pd.DataFrame([dict(dataset="D1", model="chen", method="B0",
                            split_type="temporal", seed=42, month="2013-07",
                            month_idx=1, sample_id="a", y_true=1, y_pred=1)])
        for bad in [row.assign(y_true=.5), row.assign(sample_id=None),
                    pd.concat([row,row.assign(month="2013-08")])]:
            with self.assertRaises(ValueError):
                validate_prediction_dataframe(bad)
