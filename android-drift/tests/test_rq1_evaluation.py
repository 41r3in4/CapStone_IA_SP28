"""Unit tests for the AUT module and TESSERACT C1-C3 verification — IA27SP-08 (Proposal 12/2026)."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAS_PANDAS = importlib.util.find_spec("pandas") is not None


class MinimalEvaluationImportTests(unittest.TestCase):
    """Ensure minimal baseline imports (`measure`, `select_window`, `summarize`) work without pandas."""

    def test_measure_backward_compatible(self):
        from src.evaluation.metrics import measure

        res = measure(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        self.assertEqual((res["tp"], res["fp"], res["tn"], res["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(res["f1"], 0.5)
        self.assertAlmostEqual(res["precision"], 0.5)
        self.assertAlmostEqual(res["recall"], 0.5)


@unittest.skipUnless(HAS_PANDAS, "pandas not installed in minimal environment")
class Proposal122026AUTAndC1C3Tests(unittest.TestCase):
    """Verify AUT (Eq. 5 + rolling 12m Table 4) and TESSERACT C1-C3 fail-fast / isolation checks."""

    def test_binary_metrics_and_aut_trapezoidal_eq5(self):
        import pandas as pd
        from src.evaluation.aut import compute_aut, compute_aut_table_per_seed
        from src.evaluation.metrics import (
            compute_binary_classification_metrics,
            evaluate_monthly_predictions,
        )

        # Exact manual values: TP=3, FN=1, FP=1, TN=5
        y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
        y_score = [0.95, 0.90, 0.80, 0.40, 0.70, 0.20, 0.15, 0.10, 0.05, 0.01]
        m = compute_binary_classification_metrics(y_true, y_pred, y_score=y_score)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (3, 1, 1, 5))
        self.assertAlmostEqual(m["f1"], 0.75)
        self.assertAlmostEqual(m["fnr"], 0.25)
        self.assertAlmostEqual(m["fpr"], 1.0 / 6.0)
        self.assertGreater(m["roc_auc"], 0.8)

        # Zero-division safety
        m_zero = compute_binary_classification_metrics([0, 0, 0], [0, 0, 0])
        self.assertEqual((m_zero["f1"], m_zero["fnr"], m_zero["fpr"]), (0.0, 0.0, 0.0))

        # Exact AUT properties (Eq. 5)
        self.assertAlmostEqual(compute_aut([0.82] * 24), 0.82)
        self.assertAlmostEqual(compute_aut(np.linspace(1.0, 0.0, 25)), 0.5)
        self.assertAlmostEqual(compute_aut([1.0, 1.0, 1.0, 0.0, 0.0], window_n=3), 1.0)
        self.assertAlmostEqual(compute_aut([1.0, 1.0, 1.0, 0.0, 0.0]), 0.625)
        with self.assertRaises(ValueError):
            compute_aut([0.9])
        with self.assertRaises(ValueError):
            compute_aut([0.9, np.nan, 0.8])
        with self.assertRaises(ValueError):
            compute_aut([0.9, 0.8, 0.7], window_n=12)

        # Sample-level -> monthly metrics -> multi-horizon AUT per seed (comparing methods on same model)
        rows = []
        for method_name, miss_after in (("C1_Random_U2", 4), ("C2_PseudoLoss_U2", 10)):
            for m_idx in range(1, 13):
                for i in range(20):
                    yt = 1 if i < 2 else 0
                    yp = 0 if (yt == 1 and m_idx > miss_after and i == 0) else yt
                    rows.append(
                        {
                            "dataset": "D2_AndroZoo",
                            "model": "HiCon",
                            "method": method_name,
                            "split_type": "temporal",
                            "seed": 42,
                            "month": f"2020-{m_idx:02d}",
                            "month_idx": m_idx,
                            "sample_id": f"S_{m_idx}_{i}",
                            "y_true": yt,
                            "y_pred": yp,
                        }
                    )
        monthly = evaluate_monthly_predictions(pd.DataFrame(rows))
        aut_tbl = compute_aut_table_per_seed(monthly, horizons=(12, None))
        c1_aut = float(aut_tbl[(aut_tbl["method"] == "C1_Random_U2") & (aut_tbl["horizon_label"] == "12m")]["aut_f1"].iloc[0])
        c2_aut = float(aut_tbl[(aut_tbl["method"] == "C2_PseudoLoss_U2") & (aut_tbl["horizon_label"] == "12m")]["aut_f1"].iloc[0])
        self.assertGreater(c2_aut, c1_aut)

    def test_rolling_12m_aut_proposal_table4(self):
        import pandas as pd
        from src.evaluation.aut import compute_rolling_12m_aut, compute_rolling_12m_aut_table

        months = [f"{y}-{m:02d}" for y in (2020, 2021) for m in range(1, 13)]
        curve = np.linspace(1.0, 0.0, 24)
        res_slide = compute_rolling_12m_aut(curve, months=months, window_months=12, step=1)
        self.assertEqual(res_slide["n_windows"], 13)
        self.assertEqual(res_slide["windows"][0]["start_month"], "2020-01")
        self.assertEqual(res_slide["windows"][0]["end_month"], "2020-12")
        self.assertEqual(res_slide["windows"][-1]["start_month"], "2021-01")
        self.assertEqual(res_slide["windows"][-1]["end_month"], "2021-12")
        self.assertAlmostEqual(res_slide["mean"], 0.5, places=6)
        self.assertGreater(res_slide["std"], 0.0)

        res_yearly = compute_rolling_12m_aut(curve, months=months, window_months=12, step=12)
        self.assertEqual(res_yearly["n_windows"], 2)
        self.assertGreater(res_yearly["windows"][0]["aut"], res_yearly["windows"][1]["aut"])

        monthly_df = pd.DataFrame(
            {
                "dataset": "D2_AndroZoo",
                "model": "HiCon",
                "method": "C2_PseudoLoss_U2",
                "split_type": "temporal",
                "seed": 42,
                "month_idx": np.arange(1, 25),
                "month": months,
                "f1": curve,
                "fnr": 1.0 - curve,
                "fpr": np.full(24, 0.01),
            }
        )
        tbl = compute_rolling_12m_aut_table(monthly_df, window_months=12, step=1)
        self.assertEqual(len(tbl), 1)
        self.assertEqual(int(tbl.loc[0, "n_windows"]), 13)
        self.assertAlmostEqual(float(tbl.loc[0, "aut_12m_f1_mean"]), 0.5, places=6)
        self.assertAlmostEqual(float(tbl.loc[0, "aut_12m_fpr_mean"]), 0.01, places=6)

        with self.assertRaises(ValueError):
            compute_rolling_12m_aut([0.9] * 6, window_months=12)

    def test_dedup_c1_c3_fail_fast_and_isolation_proposal_12_2026(self):
        import pandas as pd
        from scipy import sparse
        from src.evaluation.tesseract_protocol import (
            TesseractViolationError,
            assert_monthly_tesseract_step,
            create_stratified_random_split,
            create_temporal_splits,
            deduplicate_feature_vectors,
            enforce_spatial_malware_ratio,
            validate_monitoring_isolation,
            validate_tesseract_constraints,
        )

        # Build 24 clean months (12m train + 6m validation + 6m test) with 10% malware
        rows = []
        for m_idx in range(1, 25):
            year = 2019 + (m_idx - 1) // 12
            month_num = (m_idx - 1) % 12 + 1
            m_str = f"{year}-{month_num:02d}"
            for i in range(50):
                rows.append(
                    {
                        "sample_id": f"APK_{m_str}_{i:03d}",
                        "timestamp": f"{m_str}-{(i % 27) + 1:02d}",
                        "y_true": 1 if i < 5 else 0,
                    }
                )
        meta = pd.DataFrame(rows)

        # 1. Earliest-occurrence feature deduplication + label conflict reporting (Table 4)
        rng = np.random.default_rng(42)
        X_dense = rng.integers(0, 2, size=(len(meta), 32))
        X_dense[600] = X_dense[0]
        meta_dup = meta.copy()
        meta_dup.loc[600, "y_true"] = 1 - int(meta_dup.loc[0, "y_true"])
        dedup = deduplicate_feature_vectors(meta_dup, sparse.csr_matrix(X_dense))
        self.assertEqual(dedup.n_before, len(meta))
        self.assertEqual(dedup.n_removed, 1)
        self.assertEqual(dedup.conflicting_label_groups, 1)
        self.assertIn(0, dedup.kept_indices)
        self.assertNotIn(600, dedup.kept_indices)

        # 2. Full Proposal 12/2026 split: 12m train, C=20%, 6m validation, V=10%/month
        ts = create_temporal_splits(
            meta,
            initial_train_months=12,
            validation_months=6,
            calibration_ratio=0.20,
            monitoring_ratio=0.10,
            seed=42,
        )
        self.assertEqual(len(ts.train_months), 12)
        self.assertEqual(len(ts.validation_months), 6)
        self.assertEqual(len(ts.test_months), 6)
        self.assertEqual(len(ts.monitoring_windows), 6)

        train_df = meta.iloc[ts.train_indices]
        cal_df = meta.iloc[ts.calibration_indices]
        val_dfs = [(i, lbl, meta.iloc[idx]) for i, lbl, idx in ts.validation_windows]
        test_dfs = [(i, lbl, meta.iloc[idx]) for i, lbl, idx in ts.test_windows]
        mon_dfs = [(i, lbl, meta.iloc[idx]) for i, lbl, idx in ts.monitoring_windows]

        # Clean pass with sparse feature matrix leakage verification
        X_clean = sparse.csr_matrix(rng.integers(0, 2, size=(len(meta), 48)))
        report = validate_tesseract_constraints(
            train_df,
            test_dfs,
            X_train=X_clean[ts.train_indices],
            X_test_windows=[X_clean[idx] for _, _, idx in ts.test_windows],
            calibration_df=cal_df,
            validation_windows=val_dfs,
            monitoring_windows=mon_dfs,
            fail_fast=True,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.no_calibration_leakage_ok)
        self.assertTrue(report.no_validation_leakage_ok)
        self.assertTrue(report.no_monitoring_leakage_ok)

        # 3. Fail-fast per-month C1-C3 and monitoring V isolation checks (Table 4)
        mon_ids_all = set(pd.concat([d for _, _, d in mon_dfs])["sample_id"].astype(str))
        seen_ids = set(train_df["sample_id"].astype(str))
        max_train_ts = pd.to_datetime(train_df["timestamp"]).max()

        step_ok = assert_monthly_tesseract_step(
            max_train_ts, test_dfs[0][1], test_dfs[0][2], seen_ids, monitoring_ids=mon_ids_all
        )
        self.assertEqual(step_ok["month"], test_dfs[0][1])

        # C1 violation (future/past timestamp leakage)
        bad_c1 = test_dfs[0][2].copy()
        bad_c1.iloc[0, bad_c1.columns.get_loc("timestamp")] = "2019-06-01"
        with self.assertRaises(TesseractViolationError):
            assert_monthly_tesseract_step(max_train_ts, test_dfs[0][1], bad_c1, seen_ids)

        # C2 violation (two calendar months mixed in one window)
        bad_c2 = pd.concat([test_dfs[0][2], test_dfs[1][2]], ignore_index=True)
        with self.assertRaises(TesseractViolationError):
            assert_monthly_tesseract_step(max_train_ts, test_dfs[0][1], bad_c2, seen_ids)

        # C3 violation (unrealistic 50% malware ratio)
        bad_c3 = test_dfs[0][2].copy()
        bad_c3["y_true"] = [1 if i < len(bad_c3) // 2 else 0 for i in range(len(bad_c3))]
        with self.assertRaises(TesseractViolationError):
            assert_monthly_tesseract_step(max_train_ts, test_dfs[0][1], bad_c3, seen_ids)

        # Monitoring V leakage detection
        leaked_mon_id = next(iter(mon_ids_all))
        ok_iso, _ = validate_monitoring_isolation(mon_ids_all, {"train": seen_ids}, fail_fast=True)
        self.assertTrue(ok_iso)
        with self.assertRaises(TesseractViolationError):
            validate_monitoring_isolation(mon_ids_all, {"queried": {leaked_mon_id}}, fail_fast=True)

        # 4. Stratified random split + C3 spatial ratio downsampling (for D3 LAMDA)
        y_bal = np.array([1] * 200 + [0] * 800)
        r_tr, r_te = create_stratified_random_split(y_bal, train_size=0.25, seed=42)
        self.assertEqual(len(set(r_tr) & set(r_te)), 0)
        adj = enforce_spatial_malware_ratio(r_te, y_bal, target_ratio=0.10, seed=42)
        self.assertLess(abs(float(y_bal[adj].mean()) - 0.10), 0.01)


if __name__ == "__main__":
    unittest.main()
