FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-baselines.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-baselines.txt
COPY driftlab/ driftlab/
COPY src/ src/
COPY configs/ configs/
COPY tests/ tests/
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-p", "test_b1_retraining.py"]
