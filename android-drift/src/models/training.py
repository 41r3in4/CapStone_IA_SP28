"""Shared fitting and prediction for the fixed and retrained models."""
import numpy as np

from src.models.mlp import MLPModel
from src.models.svm import LinearSVMModel


def fit_once(name, X, y, train, seed, epochs):
    """Tạo mô hình mới cho mỗi nhánh và chỉ học từ những dòng thuộc train của nhánh đó."""
    if set(y[train]) != {0, 1}:
        raise ValueError("Train phải có đủ hai lớp.")
    if name == "svm":
        model = LinearSVMModel(seed=seed)
        model.fit(X[train], y[train])
        backend = type(model.model).__name__
    else:
        model = MLPModel(X.shape[1], hidden_dim=32, seed=seed)
        model.fit(X[train], y[train], epochs=epochs, lr=0.05, batch_size=64, seed=seed)
        backend = "MLPModel"
    return model, backend


def predict(model, X):
    """Dùng điểm quyết định cho SVM, xác suất cho MLP. Mỗi hàng nhận đúng một dự đoán."""
    if isinstance(model, LinearSVMModel):
        score = model.decision_scores(X)
        pred = (score > 0).astype(int)
    else:
        score = model.predict_proba(X)
        pred = (score >= 0.5).astype(int)
    if len(pred) != X.shape[0] or not np.isfinite(score).all():
        raise ValueError("Số lượng dự đoán hoặc giá trị điểm không hợp lệ.")
    return score, pred
