# Drift-Resilient Android Malware Detection — Environment & Baseline Models (`Capstone-IA04-env-models`)

Part of the **IA27SP-08 Capstone Project** at FPT University Da Nang: *Drift-resilient Android Malware Detection with Continual and Active Learning*.

## Overview
Android malware detectors often achieve inflated F1 scores under random train/test splits, then degrade rapidly over time due to **concept drift**. This module provides a reproducible **Dockerized Python 3.11 environment** and **baseline classifiers (Linear SVM & MLP)** evaluated under both random and temporal (TESSERACT-style) splits on drifting synthetic data.

## Tech Stack
- **Language:** Python 3.11
- **ML & Scientific Computing:** `scikit-learn`, `NumPy`, `SciPy`, `pandas`
- **Containerization & Reproducibility:** Docker, Docker Compose
- **Testing:** `unittest`

## My Role
- Designed and containerized the reproducible Python/ML environment (`Dockerfile`, `docker-compose.yml`, `requirements.txt`).
- Implemented the **Drebin-style Linear SVM** baseline (`LinearSVC`, supporting both dense arrays and CSR sparse matrices).
- Implemented the **MLP** baseline with an explicit latent encoder `encode(X)` and `predict_proba(X)` interface for downstream drift detection (Conformal Evaluation / CADE), Active Learning, and Continual Learning (EWC / Replay).
- Built a temporal vs. random split benchmark (`src/run_experiment.py`) and automated unit tests (`tests/test_models.py`).

## Project Structure
```text
Capstone-IA04-env-models/
├── Dockerfile               # Reproducible Python 3.11 environment
├── docker-compose.yml       # Volume mounts for data/ and runs/
├── requirements.txt         # Pinned Python dependencies
├── src/
│   ├── synthetic_data.py    # 20-month binary feature generator with concept drift (~10% malware)
│   ├── linear_svm.py        # LinearSVC baseline (dense & CSR sparse)
│   ├── mlp_model.py         # Binary MLP with encode() & predict_proba()
│   └── run_experiment.py    # Random vs. Temporal split comparison & CSV prediction export
└── tests/
    └── test_models.py       # Unit tests (4/4 passing)
```

## Quick Start (Docker)
```bash
# 1. Build image
docker build -t capstone-ia04-env-models:v1 .

# 2. Run unit tests inside container
docker run --rm capstone-ia04-env-models:v1

# 3. Run Linear SVM vs. MLP benchmark (outputs saved to ./runs/baseline_demo)
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/runs:/app/runs" capstone-ia04-env-models:v1 python -m src.run_experiment
```

## Outputs
Running `src.run_experiment` writes to `runs/baseline_demo/`:
- `summary.json`: Random split F1 vs. Temporal split monthly F1 and AUT(F1) for Linear SVM & MLP.
- `predictions_linear_svm.csv` & `predictions_mlp.csv`: standardized columns (`sample_id,month,label,score,prediction`) for downstream Metrics & AUT evaluation.
