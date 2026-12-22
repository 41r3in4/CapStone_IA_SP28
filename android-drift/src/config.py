"""Shared experiment defaults. YAML files use JSON syntax for stdlib parsing."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(name):
    path = ROOT / "configs" / f"{name}.yaml"
    return json.loads(path.read_text(encoding="utf-8-sig"))


DATASETS = {
    key: (item["folder"], item["train_year"], item["last_year"])
    for key, item in load_config("dataset").items()
}
BASELINE = load_config("baseline")
EXPERIMENT = load_config("experiment")
