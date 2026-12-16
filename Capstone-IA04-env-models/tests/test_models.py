import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from src.linear_svm import LinearSVMModel
from src.mlp_model import MLPModel
from src.run_experiment import run_all
from src.synthetic_data import generate_synthetic_csv, load_synthetic_csv


class ModelBaselineTests(unittest.TestCase):
    def test_synthetic_generation_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_synthetic_csv(Path(tmp) / "demo.csv", n_months=15, samples_per_month=40, n_features=16)
            ids, months, y, X, cols = load_synthetic_csv(path)
            self.assertEqual(len(ids), 600)
            self.assertEqual(len(set(months)), 15)
            self.assertEqual(X.shape, (600, 16))
            self.assertEqual(len(cols), 16)
            self.assertEqual(set(y.tolist()), {0, 1})

    def test_linear_svm_dense_and_sparse(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(-1.0, 0.3, (40, 10)), rng.normal(1.0, 0.3, (40, 10))])
        y = np.array([0] * 40 + [1] * 40)

        svm_dense = LinearSVMModel(seed=0).fit(X, y)
        self.assertGreater((svm_dense.predict(X) == y).mean(), 0.95)

        X_csr = sparse.csr_matrix(X)
        svm_csr = LinearSVMModel(seed=0).fit(X_csr, y)
        self.assertEqual(svm_csr.decision_scores(X_csr).shape, (80,))
        self.assertGreater((svm_csr.predict(X_csr) == y).mean(), 0.95)

    def test_mlp_encode_proba_and_loss_decreases(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(-1.0, 0.4, (60, 12)), rng.normal(1.0, 0.4, (60, 12))])
        y = np.array([0] * 60 + [1] * 60)

        mlp = MLPModel(input_dim=12, hidden_dim=16, seed=1)
        history = mlp.fit(X, y, epochs=20, lr=0.05, batch_size=32, seed=1)
        self.assertLess(history[-1], history[0])

        z = mlp.encode(X)
        probs = mlp.predict_proba(X)
        self.assertEqual(z.shape, (120, 16))
        self.assertTrue(np.all(z >= 0.0))
        self.assertEqual(probs.shape, (120,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertGreater((mlp.predict(X) == y).mean(), 0.95)

    def test_end_to_end_experiment_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = run_all(data_path=root / "demo.csv", output_dir=root / "out", seed=7)
            self.assertTrue((root / "out" / "summary.json").exists())
            self.assertTrue((root / "out" / "predictions_linear_svm.csv").exists())
            self.assertTrue((root / "out" / "predictions_mlp.csv").exists())
            self.assertIsNotNone(summary["temporal_split"]["linear_svm"]["aut_f1"])
            self.assertIsNotNone(summary["temporal_split"]["mlp"]["aut_f1"])


if __name__ == "__main__":
    unittest.main()
