"""Drebin-style Linear SVM baseline (frozen) supporting both dense arrays and CSR matrices."""
from sklearn.svm import LinearSVC


class LinearSVMModel:
    def __init__(self, C=1.0, seed=42, max_iter=2000):
        self.C = C
        self.seed = seed
        self.max_iter = max_iter
        self.clf = LinearSVC(
            C=self.C,
            random_state=self.seed,
            dual="auto",
            max_iter=self.max_iter,
        )

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def decision_scores(self, X):
        """Return uncalibrated signed distance to the separating hyperplane."""
        return self.clf.decision_function(X)

    def predict(self, X):
        return self.clf.predict(X).astype(int)
