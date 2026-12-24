import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from src.models.svm import LinearSVMModel
from src.models.mlp import MLPModel
from src.baselines.run_experiment import run_all
from src.datasets.ia04 import load_npz_folder
from src.datasets.synthetic_data import generate_synthetic_csv, load_synthetic_csv


class ModelBaselineTests(unittest.TestCase):
    def test_missing_input_does_not_create_synthetic_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                run_all(data_path=path, output_dir=Path(tmp) / "out")
            self.assertFalse(path.exists())

    def test_npz_directory_and_lfs_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "2019-01_selected.npz"
            path.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "git lfs pull"):
                load_npz_folder(folder)
            np.savez(path, X_train=[[0, 1], [1, 0]], y_train=[0, 4])
            np.savez(folder / "2019-02_selected.npz", X_train=[[1, 0], [1, 1]], y_train=[4, 2])
            _, months, labels, features = load_npz_folder(folder)
            self.assertEqual(months.tolist(), ["2019-01", "2019-01", "2019-02"])
            self.assertEqual(labels.tolist(), [0, 1, 1])
            self.assertEqual(features.shape, (3, 2))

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
            data = generate_synthetic_csv(root / "demo.csv", seed=7)
            summary = run_all(data_path=data, output_dir=root / "out", seed=7)
            self.assertTrue((root / "out" / "summary.json").exists())
            self.assertTrue((root / "out" / "predictions_linear_svm.csv").exists())
            self.assertTrue((root / "out" / "predictions_mlp.csv").exists())
            self.assertIsNotNone(summary["temporal_split"]["linear_svm"]["aut_f1"])
            self.assertIsNotNone(summary["temporal_split"]["mlp"]["aut_f1"])


if __name__ == "__main__":
    unittest.main()
