import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class GDLogisticRegression(ClassifierMixin, BaseEstimator):
    """Логистическая регрессия с L2 (как в sklearn), обучение - градиентный спуск Нестерова."""

    def __init__(self, C=1.0, class_weight=None, max_iter=20000, tol=1e-7):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, t = np.unique(y, return_inverse=True)
        t = t.astype(float)
        n, d = X.shape
        s = np.ones(n)
        if self.class_weight == "balanced":
            s = n / (2.0 * np.bincount(t.astype(int)))[t.astype(int)]

        # стандартизуем внутри, а штраф пересчитываем, чтобы минимум остался тем же
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Z = np.hstack([(X - mu) / sd, np.ones((n, 1))])
        pen = np.append(1.0 / (self.C * n) / sd ** 2, 0.0)   # свободный член не штрафуем

        L = 0.25 * s.max() * np.linalg.eigvalsh(Z.T @ Z / n).max() + pen.max()
        step = 1.0 / L

        def grad(w):
            return Z.T @ (s * (sigmoid(Z @ w) - t) / n) + pen * w

        w = np.zeros(d + 1)
        look = w.copy()
        m = 1.0
        for it in range(1, self.max_iter + 1):
            g = grad(look)
            new = look - step * g
            if g @ (new - w) > 0:   # пошли не туда - сбрасываем момент
                m = 1.0
            m_next = (1 + np.sqrt(1 + 4 * m ** 2)) / 2
            look = new + (m - 1) / m_next * (new - w)
            w, m = new, m_next
            if np.abs(grad(w)).max() < self.tol:
                break
        self.n_iter_ = it
        v, c = w[:-1], w[-1]
        self.coef_ = (v / sd)[None, :]
        self.intercept_ = np.array([c - (v * mu / sd).sum()])
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class ElasticLinearRegression(RegressorMixin, BaseEstimator):
    """alpha=0 - МНК, l1_ratio=0 - Ridge (оба через SVD), иначе Elastic Net / Lasso."""

    def __init__(self, alpha=0.0, l1_ratio=0.0, max_iter=5000, tol=1e-8):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        mx, my = X.mean(0), y.mean()
        Xc, yc = X - mx, y - my
        if self.l1_ratio == 0:
            U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
            if self.alpha == 0:
                keep = sv > sv.max() * max(Xc.shape) * np.finfo(float).eps
                f = np.where(keep, 1.0 / np.where(keep, sv, 1.0), 0.0)
            else:
                f = sv / (sv ** 2 + self.alpha)
            w = Vt.T @ (f * (U.T @ yc))
        else:
            w = self._coord_descent(Xc, yc)
        self.coef_ = w
        self.intercept_ = my - mx @ w
        return self

    def _coord_descent(self, X, y):
        n, d = X.shape
        l1 = n * self.alpha * self.l1_ratio
        l2 = n * self.alpha * (1 - self.l1_ratio)
        norms = (X ** 2).sum(0)
        w = np.zeros(d)
        r = y.copy()
        for it in range(self.max_iter):
            max_step = 0.0
            for j in range(d):
                if norms[j] == 0:
                    continue
                old = w[j]
                rho = X[:, j] @ r + norms[j] * old
                w[j] = np.sign(rho) * max(abs(rho) - l1, 0.0) / (norms[j] + l2)
                if w[j] != old:
                    r -= X[:, j] * (w[j] - old)
                    max_step = max(max_step, abs(w[j] - old))
            if max_step < self.tol:
                break
        self.n_iter_ = it + 1
        return w

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
