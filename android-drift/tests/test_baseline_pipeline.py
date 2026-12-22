"""Exercise the public commands in an isolated copy without real NPZ files."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class BaselinePipelineTests(unittest.TestCase):
    def test_d2_with_synthetic_features(self):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "android drift"
            for folder in ("src", "driftlab"):
                shutil.copytree(source / folder, project / folder,
                                ignore=shutil.ignore_patterns("__pycache__"))
            (project / "configs").mkdir()
            for name in ("dataset", "experiment", "baseline"):
                shutil.copyfile(source / "configs" / f"{name}.yaml",
                                project / "configs" / f"{name}.yaml")
            data = project / "data/gen_androzoo_drebin"
            data.mkdir(parents=True)
            (data / "family_idx.json").write_text('{"benign":0,"example":2}', encoding="utf-8")
            periods = ["2019-01to2019-12"] + [
                f"{year}-{month:02}" for year in (2020, 2021) for month in range(1, 13)
            ]
            y = np.tile([0., 2.], 10)
            for period in periods:
                np.savez_compressed(data / f"{period}_selected.npz",
                                    X_train=np.column_stack([y != 0, np.arange(20) % 3]),
                                    y_train=y, y_mal_family=np.array(["example"] * 10))

            def run(script, *args):
                proc = subprocess.run([sys.executable, "-X", "utf8", project / "src" / script, *args],
                                      cwd=tmp, capture_output=True, encoding="utf-8")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            split = project / "data/splits/D2_s42"
            run("baselines/random_split.py", "--input", data, "--output", split / "random")
            run("preprocessing/temporal_split.py", "--input", data, "--output", split / "temporal",
                "--train-start", "2019-01", "--train-end", "2019-12", "--test-end", "2021-12")
            b0 = project / "results/metrics/b0/D2_s42"
            b1 = project / "results/metrics/b1/D2_s42"
            run("baselines/b0_no_update.py", "--dataset", "D2", "--epochs", "1")
            run("evaluation/verify_b0.py", "--output", b0, "--splits", split)
            run("baselines/b1_retraining.py", "--dataset", "D2", "--epochs", "1", "--b0", b0)
            run("evaluation/verify_b1.py", "--output", b1)
            summary = json.loads((b1 / "summary.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(len(summary["results"]), 4)
            self.assertEqual({row["fit_count"] for row in summary["results"]}, {4, 24})
