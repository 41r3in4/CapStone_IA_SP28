# Nguồn: Test_Tung/Capstone-IA04-env-models/src. Bổ sung chú thích cho các baseline.
"""Binary MLP baseline with explicit latent encoder encode(X) for future AL/CL integration."""
import numpy as np


def sigmoid(z):
    """Đổi logit thành xác suất và giới hạn độ lớn để tránh tràn số."""
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


class MLPModel:
    """One-hidden-layer MLP: Input(d) -> Linear(H) -> ReLU -> Linear(1) -> Sigmoid."""

    def __init__(self, input_dim, hidden_dim=32, seed=42):
        """Khởi tạo trọng số theo seed và đặt các hệ số chệch ban đầu bằng 0."""
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), hidden_dim),
            "b2": np.zeros(1, dtype=np.float64),
        }

    def encode(self, X):
        """Biến mỗi vector đầu vào thành biểu diễn ẩn qua một lớp ReLU."""
        return np.maximum(0.0, X @ self.params["W1"] + self.params["b1"])

    def predict_proba(self, X):
        """Tính xác suất lớp Malware cho từng mẫu bằng sigmoid."""
        logits = self.encode(X) @ self.params["W2"] + self.params["b2"][0]
        return sigmoid(logits)

    def predict(self, X, threshold=0.5):
        """Gán nhãn Malware nếu xác suất đạt ngưỡng đã đặt, mặc định là 0,5."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def _loss_and_grad(self, X, y):
        """Tính mất mát nhị phân và đạo hàm các tham số trên một lô huấn luyện."""
        a = X @ self.params["W1"] + self.params["b1"]
        h = np.maximum(a, 0.0)
        logits = h @ self.params["W2"] + self.params["b2"][0]
        probs = sigmoid(logits)

        # Numerically stable Binary Cross-Entropy
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        delta = (probs - y) / len(y)

        dh = delta[:, None] * self.params["W2"][None, :] * (a > 0.0)
        grads = {
            "W1": X.T @ dh,
            "b1": dh.sum(axis=0),
            "W2": h.T @ delta,
            "b2": np.array([delta.sum()], dtype=np.float64),
        }
        return loss, grads

    def fit(self, X, y, epochs=25, lr=0.05, batch_size=64, seed=42):
        """Trộn mẫu theo seed, cập nhật trọng số theo từng lô rồi trả về mất mát từng epoch."""
        rng = np.random.default_rng(seed)
        history = []
        n = len(y)
        for _ in range(epochs):
            perm = rng.permutation(n)
            epoch_losses = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                loss, grads = self._loss_and_grad(X[idx], y[idx])
                if not np.isfinite(loss):
                    raise FloatingPointError("Non-finite loss during MLP training")
                norm = np.sqrt(sum(np.sum(g * g) for g in grads.values()))
                clip = min(1.0, 10.0 / max(norm, 1e-12))
                for k in self.params:
                    self.params[k] -= lr * grads[k] * clip
                epoch_losses.append(loss)
            history.append(float(np.mean(epoch_losses)))
        return history
