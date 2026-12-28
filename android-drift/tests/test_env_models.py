import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from src.env_models.linear_svm import LinearSVMModel
from src.env_models.synthetic_data import (
    generate_synthetic_csv,
    load_csr_dataset,
    load_synthetic_csv,
    save_csr_dataset,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    from src.env_models.mlp_model import MLPModel
    from src.env_models.run_experiment import PREDICTION_FIELDS, run_all


class ModelBaselineTests(unittest.TestCase):
    def test_synthetic_generation_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_synthetic_csv(
                Path(tmp) / "demo.csv",
                n_months=24,
                samples_per_month=50,
                n_features=16,
            )
            ids, months, y, X, cols = load_synthetic_csv(path)
            self.assertEqual(len(ids), 1200)
            self.assertEqual(len(set(months)), 24)
            self.assertEqual(X.shape, (1200, 16))
            self.assertEqual(len(cols), 16)
            self.assertEqual(set(y.tolist()), {0, 1})

    def test_csr_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_synthetic_csv(
                Path(tmp) / "demo.csv",
                n_months=14,
                samples_per_month=30,
                n_features=16,
            )
            ids, months, y, X_csr, cols = load_synthetic_csv(path, as_sparse=True)
            csr_dir = save_csr_dataset(Path(tmp) / "csr_data", ids, months, y, X_csr, cols)
            ids2, months2, y2, X2, cols2 = load_csr_dataset(csr_dir)
            self.assertTrue(sparse.isspmatrix_csr(X2))
            self.assertEqual(X2.shape, X_csr.shape)
            self.assertEqual(cols2, cols)
            np.testing.assert_array_equal(ids2, ids)
            np.testing.assert_array_equal(months2, months)
            np.testing.assert_array_equal(y2, y)

    def test_linear_svm_dense_sparse_and_balanced(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(-1.0, 0.3, (90, 10)), rng.normal(1.0, 0.3, (10, 10))])
        y = np.array([0] * 90 + [1] * 10)
        feat_names = [f"f_{i}" for i in range(10)]

        svm_dense = LinearSVMModel(class_weight="balanced", seed=0).fit(X, y)
        self.assertEqual(svm_dense.clf.class_weight, "balanced")
        self.assertGreater((svm_dense.predict(X) == y).mean(), 0.95)
        self.assertEqual(len(svm_dense.top_features(feat_names, k=5)), 5)

        X_csr = sparse.csr_matrix(X)
        svm_csr = LinearSVMModel(class_weight="balanced", seed=0).fit(X_csr, y)
        self.assertEqual(svm_csr.score_samples(X_csr).shape, (100,))
        self.assertGreater((svm_csr.predict(X_csr) == y).mean(), 0.95)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed; install requirements-torch.txt")
    def test_pytorch_mlp_dense_and_csr_encode_proba(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(-1.0, 0.4, (90, 16)), rng.normal(1.0, 0.4, (30, 16))]).astype(
            np.float32
        )
        y = np.array([0] * 90 + [1] * 30)

        mlp = MLPModel(
            input_dim=16,
            hidden_dims=(32, 16),
            dropout=0.1,
            epochs=25,
            lr=1e-2,
            batch_size=32,
            seed=1,
            device="cpu",
        )
        mlp.fit(X, y)
        self.assertLess(mlp.loss_history_[-1], mlp.loss_history_[0])

        z = mlp.encode(X)
        probs = mlp.predict_proba(X)
        self.assertEqual(z.shape, (120, 16))
        self.assertTrue(np.all(z >= 0.0))
        self.assertEqual(probs.shape, (120,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertGreater((mlp.predict(X) == y).mean(), 0.95)

        # Verify CSR sparse matrix support without densifying the whole dataset
        X_csr = sparse.csr_matrix(X)
        mlp_csr = MLPModel(
            input_dim=16,
            hidden_dims=(32, 16),
            dropout=0.1,
            epochs=20,
            lr=1e-2,
            batch_size=32,
            seed=1,
            device="cpu",
        ).fit(X_csr, y)
        self.assertEqual(mlp_csr.encode(X_csr).shape, (120, 16))
        self.assertGreater((mlp_csr.predict(X_csr) == y).mean(), 0.95)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed; install requirements-torch.txt")
    def test_end_to_end_experiment_runner_and_csv_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = run_all(
                data_path=root / "demo.csv",
                output_dir=root / "out",
                seed=7,
                n_months=16,
                mlp_epochs=8,
                mlp_hidden=(32, 16),
            )
            self.assertTrue((root / "out" / "summary.json").exists())
            self.assertTrue((root / "out" / "predictions_linear_svm.csv").exists())
            self.assertTrue((root / "out" / "predictions_mlp.csv").exists())
            self.assertTrue((root / "out" / "predictions_all.csv").exists())
            self.assertIsNotNone(summary["temporal_split"]["linear_svm"]["aut_f1"])
            self.assertIsNotNone(summary["temporal_split"]["mlp"]["aut_f1"])

            with (root / "out" / "predictions_all.csv").open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, PREDICTION_FIELDS)
                rows = list(reader)
            self.assertGreater(len(rows), 0)
            self.assertEqual({r["model"] for r in rows}, {"linear_svm", "mlp"})
            self.assertEqual({r["seed"] for r in rows}, {"7"})


if __name__ == "__main__":
    unittest.main()
