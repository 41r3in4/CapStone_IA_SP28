"""Drebin-style Linear SVM baseline supporting dense arrays and CSR sparse matrices."""
import numpy as np
from sklearn.svm import LinearSVC


class LinearSVMModel:
    """Frozen LinearSVC baseline with balanced class weights for imbalanced malware data."""

    def __init__(self, C=1.0, class_weight="balanced", seed=42, max_iter=5000):
        self.C = C
        self.class_weight = class_weight
        self.seed = seed
        self.max_iter = max_iter
        self.clf = LinearSVC(
            C=self.C,
            class_weight=self.class_weight,
            random_state=self.seed,
            dual="auto",
            max_iter=self.max_iter,
        )

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def decision_scores(self, X):
        """Return uncalibrated signed distance f(x) = w.x + b to the separating hyperplane."""
        return np.asarray(self.clf.decision_function(X), dtype=np.float64)

    def score_samples(self, X):
        """Unified scoring interface for experiment runner."""
        return self.decision_scores(X)

    def predict(self, X):
        return self.clf.predict(X).astype(int)

    def top_features(self, feature_names, k=10):
        """Return top-k malware-indicative features ranked by linear weight w_j."""
        if not hasattr(self.clf, "coef_"):
            raise RuntimeError("Model must be fitted before inspecting feature weights")
        weights = np.asarray(self.clf.coef_).ravel()
        k = min(k, len(weights))
        top_idx = np.argsort(weights)[::-1][:k]
        return [(str(feature_names[i]), float(weights[i])) for i in top_idx]
