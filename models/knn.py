import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _KNN(BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform", p=2):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        self.n_features_in_ = self.X_.shape[1]
        return self

    def _dist(self, Q):
        # считаем по одному признаку, чтобы не делать массив (запросы, объекты, признаки)
        d = np.zeros((len(Q), len(self.X_)))
        for j in range(self.n_features_in_):
            diff = np.abs(Q[:, j:j + 1] - self.X_[:, j][None, :])
            if np.isinf(self.p):
                np.maximum(d, diff, out=d)
            elif self.p == 1:
                d += diff
            else:
                d += diff ** self.p
        if np.isinf(self.p) or self.p == 1:
            return d
        return d ** (1.0 / self.p)

    def kneighbors(self, X):
        Q = np.asarray(X, dtype=float)
        k = min(self.n_neighbors, len(self.X_))
        idx, dist = [], []
        for i in range(0, len(Q), 200):
            d = self._dist(Q[i:i + 200])
            nn = np.argsort(d, axis=1, kind="stable")[:, :k]
            idx.append(nn)
            dist.append(np.take_along_axis(d, nn, axis=1))
        return np.vstack(idx), np.vstack(dist)

    def _weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        # если есть сосед на расстоянии 0, голосуют только такие соседи
        zero = dist == 0
        rows = zero.any(axis=1)
        w[rows] = zero[rows].astype(float)
        return w


class NeighborsClassifier(ClassifierMixin, _KNN):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_, self.codes_ = np.unique(self.y_, return_inverse=True)
        return self

    def predict_proba(self, X):
        idx, dist = self.kneighbors(X)
        w = self._weights(dist)
        onehot = self.codes_[idx][..., None] == np.arange(len(self.classes_))
        votes = (onehot * w[..., None]).sum(axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class NeighborsRegressor(RegressorMixin, _KNN):
    def predict(self, X):
        idx, dist = self.kneighbors(X)
        w = self._weights(dist)
        return (w * self.y_[idx].astype(float)).sum(axis=1) / w.sum(axis=1)
