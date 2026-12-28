# Drift-Resilient Android Malware Detection — Environment & Baseline Models (`Capstone-IA04-env-models`)

Part of the **IA27SP-08 Capstone Project** at FPT University Da Nang: *Drift-resilient Android Malware Detection with Continual and Active Learning*.

## Overview
Android malware detectors often achieve inflated F1 scores under random train/test splits, then degrade rapidly over time due to **concept drift**. This module provides a reproducible **Dockerized Python 3.11 environment** and **baseline classifiers (Linear SVM & PyTorch MLP)** evaluated under both random and temporal (TESSERACT-style B0 frozen) splits on drifting synthetic data and high-dimensional CSR sparse datasets (D1/D2 Drebin).

## Tech Stack
- **Language:** Python 3.11
- **ML & Deep Learning:** `scikit-learn`, `PyTorch`, `NumPy`, `SciPy`, `pandas`, `matplotlib`
- **Containerization & Reproducibility:** Docker, Docker Compose, pinned `requirements.txt`
- **Testing:** `unittest`

## My Role
- Designed and containerized the reproducible Python 3.11 / ML environment (`Dockerfile`, `docker-compose.yml`, `requirements.txt`).
- Implemented the **Drebin-style Linear SVM** baseline (`LinearSVC` with `class_weight="balanced"`, supporting dense & CSR sparse matrices plus feature weight inspection).
- Implemented the **PyTorch MLP** baseline (`Input -> 256 -> 64 -> 1`, ReLU, Dropout, Adam, class-weighted `BCEWithLogitsLoss`) with CSR mini-batching and an explicit latent encoder `encode(X)` for downstream drift detection (Conformal Evaluation / CADE), Contrastive Learning, Active Learning, and Continual Learning (EWC / Replay).
- Built a temporal (B0) vs. random split benchmark (`src/run_experiment.py`), standardized CSV prediction export (`sample_id,month,y_true,y_pred,score,model,seed`), monthly F1 plot (`f1_over_time.png`), and automated unit tests (`tests/test_models.py`).

## Project Structure
```text
Capstone-IA04-env-models/
├── Dockerfile               # Reproducible Python 3.11 + PyTorch CPU environment
├── docker-compose.yml       # Volume mounts for data/ and runs/
├── requirements.txt         # Pinned Python dependencies
├── src/
│   ├── synthetic_data.py    # 24-month drifting synthetic generator + CSV & CSR (.npz) loaders
│   ├── linear_svm.py        # LinearSVC baseline (class_weight="balanced", dense & CSR sparse)
│   ├── mlp_model.py         # PyTorch MLP (256 -> 64 -> 1) with encode(), predict_proba(), CSR batching
│   └── run_experiment.py    # Random vs. Temporal (B0) split benchmark, CSV export & F1 plot
└── tests/
    └── test_models.py       # Unit tests (5/5 passing)
```

## Quick Start (Docker, run inside `android-drift/`)
```bash
# 1. Build image
docker build -f Dockerfile.torch -t android-drift-torch:v1 .

# 2. Run unit tests inside container
docker run --rm android-drift-torch:v1

# 3. Run Linear SVM vs. PyTorch MLP benchmark (outputs saved to ./runs/baseline_demo)
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/runs:/app/runs" android-drift-torch:v1 python -m src.env_models.run_experiment
```

## Quick Start (Local Python 3.11, run inside `android-drift/`)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-torch.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -m unittest discover -s tests -v
python -m src.env_models.run_experiment --output runs/baseline_demo
```

## Outputs
Running `src.run_experiment` writes to `runs/baseline_demo/`:
- `summary.json`: Random split F1 vs. Temporal split (B0) monthly F1 and `AUT(F1)` for Linear SVM & PyTorch MLP.
- `predictions_linear_svm.csv`, `predictions_mlp.csv`, `predictions_all.csv`: standardized columns (`sample_id,month,y_true,y_pred,score,model,seed`) for downstream Metrics & AUT evaluation.
- `f1_over_time.png`: Monthly F1 degradation chart comparing Random split vs. Temporal B0.
