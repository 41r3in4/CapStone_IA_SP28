"""Windows runner for Chen et al. D1. See docs/CHEN_D1.md."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "vendor/active-learning"
D1 = ROOT / "data/gen_apigraph_drebin"
OUT = ROOT / "runs/chen"
VENV = ROOT / ".venv-chen-original"
PY = VENV / "Scripts/python.exe"
COMMIT = "b73e89f687679dead5c0c76bfd4bba4d7f3e25d8"
MONTHS = [f"{y}-{m:02}" for y in range(2013, 2019) for m in range(1, 13)]
ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0",
           PYTHONUTF8="1", PYTHONNOUSERSITE="1")
ENV.pop("PYTHONPATH", None)
ENV.pop("PYTHONHOME", None)


def run(*cmd, cwd=ROOT, capture=False):
    p = subprocess.run(cmd, cwd=cwd, env=ENV, check=True,
                       stdout=subprocess.PIPE if capture else None,
                       text=True, encoding="utf-8", errors="replace")
    return p.stdout


def check_source():
    head = run("git", "rev-parse", "HEAD", cwd=SRC, capture=True).strip()
    if head != COMMIT or run("git", "status", "--porcelain", "--untracked-files=no",
                             cwd=SRC, capture=True).strip():
        raise ValueError("Check Chen source and commit before training.")
    for period in ["2012-01to2012-12", *MONTHS]:
        file = D1 / (period + "_selected.npz")
        with zipfile.ZipFile(file) as z:
            if not {"X_train.npy", "y_train.npy", "y_mal_family.npy"} <= set(z.namelist()):
                raise ValueError(f"Unexpected D1 format: {file}")
    print("OK: Chen", head[:7], "| D1: 2012 + 72 months", flush=True)


def setup():
    # Bootstrap uv without installing packages into the user's Python.
    tools = ROOT / ".venv-chen-bootstrap"
    uv = tools / "Scripts/uv.exe"
    if not PY.exists():
        if VENV.exists():
            raise ValueError(f"Incomplete environment: {VENV}")
        if not uv.exists():
            run(sys.executable, "-m", "venv", tools)
            run(tools / "Scripts/python.exe", "-m", "pip", "install", "uv")
        run(uv, "venv", "--python", "3.10", "--seed", VENV)
    run(PY, "-c", "import sys; assert sys.version_info[:2] == (3,10)")
    pip = [PY, "-m", "pip"]
    run(*pip, "install", "torch==1.12.1+cu113", "--extra-index-url",
        "https://download.pytorch.org/whl/cu113")
    run(*pip, "install", "torch==1.12.1+cu113", "numpy==1.23.5", "scipy==1.10.0",
        "pytorch-metric-learning==1.7.2", "scikit-learn==1.2.1", "joblib==1.2.0",
        "python-dateutil==2.8.2", "tqdm==4.64.0", "xgboost==1.7.3", "termcolor==2.2.0")
    run(*pip, "check")


def check_gpu():
    if not PY.is_file():
        raise ValueError("Run setup first.")
    info = run(PY, "-c", "import torch, relabel; "
               "assert torch.cuda.is_available(), 'CUDA unavailable'; "
               "torch.ones(1, device='cuda'); "
               "print(torch.__version__, torch.cuda.get_device_name(0))",
               cwd=SRC, capture=True).strip()
    print("CUDA OK:", info, flush=True)
    return info


def command(smoke):
    args = """--data gen_apigraph_drebin --benign_zero --mdate 20230501
    --train_start 2012-01 --train_end 2012-12 --test_start 2013-01
    --encoder simple-enc-mlp --classifier simple-enc-mlp --loss_func hi-dist-xent
    --enc-hidden 512-384-256-128 --mlp-hidden 100-100 --mlp-dropout 0.2
    --sampler half --bsize 1024 --optimizer sgd --scheduler step
    --learning_rate 0.003 --lr_decay_rate 0.95 --lr_decay_epochs 10,500,10
    --encoder-retrain --al_optimizer adam --warm_learning_rate 0.00015
    --xent-lambda 100 --display-interval 180 --al --count 200
    --local_pseudo_loss --reduce none --sample_reduce mean
    --result chen.csv --log_path chen.log""".split()
    args += ["--test_end", "2013-02" if smoke else "2018-12",
             "--epochs", "1" if smoke else "250", "--al_epochs", "1" if smoke else "100"]
    return [str(PY), "-u", str(SRC / "relabel.py"), *args]


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def summarize(folder, smoke=False):
    months = MONTHS[:2] if smoke else MONTHS
    stats = rows(folder / "chen_stat.csv")
    scores = rows(folder / "chen.csv")
    for table in [stats, scores]:
        if [r["date"] for r in table] != ["2012-12", *months]:
            raise ValueError("Dates missing, out of order or duplicated. No comparison.")
    samples = rows(folder / "chen_sample.csv")
    seen = {month: set() for month in months[:-1]}
    for r in samples:
        m, idx = r["date"], int(r["Index"])
        if m not in seen or idx in seen[m] or idx < 0:
            raise ValueError(f"Unexpected sample: {m} {idx}")
        seen[m].add(idx)
    if any(len(ids) != 200 for ids in seen.values()):
        raise ValueError("Expected 200 distinct samples per update.")
    log = (folder / "chen.log").read_text(encoding="utf-8", errors="replace")
    times = re.findall(r"Training Encoder model time: ([0-9.]+) seconds", log)
    if len(times) != len(months) or "time elapsed:" not in log:
        raise ValueError("Missing update timings or incomplete run.")
    f1 = []
    for r in stats[1:]:
        tp, tn, fp, fn = (int(r[k]) for k in ("TP", "TN", "FP", "FN"))
        if min(tp, tn, fp, fn) < 0 or tp+tn+fp+fn != int(r["Total"]) or tp+fn == 0:
            raise ValueError("Invalid confusion matrix for " + r["date"])
        f1.append(2*tp / (2*tp + fp + fn))
    report = dict(mode="smoke" if smoke else "full", test_months=len(months),
                  updates=len(seen), labels=len(samples),
                  initial_train_seconds=float(times[0]),
                  mean_encoder_update_seconds=statistics.mean(map(float, times[1:])))
    if not smoke:
        mean = 100 * statistics.mean(f1)
        report.update(mean_monthly_F1_pct=mean, reference_pct=92.72,
                      difference_pp=mean-92.72, within_2pp=90.72 <= mean <= 94.72)
    with (folder / "monthly_f1.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["month", "F1", "labels_selected"])
        w.writerows((m, val, len(seen.get(m, ()))) for m, val in zip(months, f1))
    text = json.dumps(report, indent=2)
    (folder / "summary.json").write_text(text, encoding="utf-8")
    print(text)


def start(smoke, gpu):
    stamp = datetime.datetime.now().strftime("%y%m%d-%H%M%S")
    folder = OUT / (("smoke-" if smoke else "full-") + stamp)
    folder.mkdir(parents=True, exist_ok=False)
    print("Output:", folder, flush=True)
    target = folder / "data" / D1.name
    target.mkdir(parents=True)
    for m in ["2012-01to2012-12", *(MONTHS[:2] if smoke else MONTHS)]:
        original = D1 / (m + "_selected.npz")
        shutil.copyfile(original, target / original.name)
    cmd = command(smoke)
    manifest = dict(commit=COMMIT, gpu=gpu, command=cmd, smoke=smoke)
    (folder / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (folder / "packages.txt").write_text(run(PY, "-m", "pip", "freeze", capture=True),
                                         encoding="utf-8")
    run(*cmd, cwd=folder)
    summarize(folder, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["setup", "check", "smoke", "full", "report"])
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "report":
        if not args.folder:
            parser.error("report requires a run folder")
        if not args.folder.resolve().is_relative_to(OUT.resolve()):
            parser.error("Regenerate summaries only in runs/chen/. Use verify_chen_d1.py for archived results.")
        cfg = json.loads((args.folder / "run.json").read_text(encoding="utf-8"))
        summarize(args.folder, cfg["smoke"])
        return
    check_source()
    if args.mode == "setup":
        setup()
    gpu = check_gpu()
    if args.mode in ["smoke", "full"]:
        start(args.mode == "smoke", gpu)


if __name__ == "__main__":
    main()
