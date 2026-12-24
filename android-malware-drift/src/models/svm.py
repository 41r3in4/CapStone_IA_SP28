# Nguồn: Test_Tung/Capstone-IA04-env-models/src. Bổ sung chú thích cho các baseline.
import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC


class LinearSVMModel:
    def __init__(self, c: float = 1.0, max_iter: int = 1000, tol: float = 1e-3, seed: int = 42):
        """Lưu C, giới hạn số vòng lặp và seed. Chưa huấn luyện mô hình ở bước này."""
        self.c = c
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self._use_sparse_sgd = False
        self.model = None

    def fit(self, X, y):
        """Học bộ phân loại tuyến tính từ tập train. Từ 5.000 cột trở lên, dùng SGD với hinge loss."""
        y_arr = np.asarray(y).reshape(-1)
        n_samples, n_features = X.shape

        if n_features >= 5000:
            self._use_sparse_sgd = True
            X_in = X if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, dtype=np.float32))
            alpha = 1.0 / max(float(self.c) * max(int(n_samples), 1), 1.0)
            self.model = SGDClassifier(
                loss="hinge",
                penalty="l2",
                alpha=alpha,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.seed,
                n_jobs=1,
            )
            self.model.fit(X_in, y_arr)
        else:
            self._use_sparse_sgd = False
            X_in = X.astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32)
            self.model = LinearSVC(
                C=self.c,
                dual=False,
                tol=self.tol,
                max_iter=self.max_iter,
                random_state=self.seed,
            )
            self.model.fit(X_in, y_arr)
        return self

    def _format_input(self, X):
        """Đưa dữ liệu dự đoán về định dạng ma trận mà bộ phân loại đã học sử dụng."""
        if self._use_sparse_sgd:
            return X if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, dtype=np.float32))
        return X.astype(np.float32) if sparse.issparse(X) else np.asarray(X, dtype=np.float32)

    def decision_scores(self, X):
        """Trả về điểm quyết định có dấu của từng mẫu. Điểm này không phải xác suất."""
        X_in = self._format_input(X)
        return np.asarray(self.model.decision_function(X_in), dtype=float).reshape(-1)

    def predict(self, X):
        """Trả về nhãn dự đoán 0 hoặc 1 cho từng hàng, giữ nguyên thứ tự đầu vào."""
        X_in = self._format_input(X)
        return np.asarray(self.model.predict(X_in)).reshape(-1)
