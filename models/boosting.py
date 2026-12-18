import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# Бустинг второго порядка на гистограммах (идея как в XGBoost / LightGBM).
# В узле считаем суммы градиентов G и гессианов H,
# gain = 1/2 [GL^2/(HL+lam) + GR^2/(HR+lam) - G^2/(H+lam)] - gamma, лист = -G/(H+lam).


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def make_bins(X, max_bins):
    """Границы корзин по квантилям для каждого признака."""
    edges = []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) <= max_bins:
            e = (u[:-1] + u[1:]) / 2.0
        else:
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, max_bins + 1)[1:-1]))
        edges.append(e)
    return edges


def to_bins(X, edges):
    return np.column_stack([np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(edges)]).astype(np.int32)


class _Boosting(BaseEstimator):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_child_weight=1.0,
                 reg_lambda=1.0, gamma=0.0, subsample=1.0, colsample=1.0, max_bins=64, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.subsample = subsample
        self.colsample = colsample
        self.max_bins = max_bins
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = self._prepare_y(np.asarray(y))
        n, d = X.shape
        self.n_features_in_ = d
        rng = np.random.default_rng(self.random_state)
        self.edges_ = make_bins(X, self.max_bins)
        self._nb = max(len(e) for e in self.edges_) + 1
        B = to_bins(X, self.edges_)
        self.base_ = self._start(y)
        F = np.full(n, self.base_)
        self.trees_ = []
        n_rows = max(1, int(round(self.subsample * n)))
        n_cols = max(1, int(round(self.colsample * d)))
        for _ in range(self.n_estimators):
            g, h = self._grad_hess(y, F)
            rows = np.arange(n) if n_rows == n else np.sort(rng.choice(n, n_rows, replace=False))
            cols = np.arange(d) if n_cols == d else np.sort(rng.choice(d, n_cols, replace=False))
            tree = self._grow(B, g, h, rows, cols, 0)
            self.trees_.append(tree)
            F += self.learning_rate * self._apply(tree, X)
        return self

    def _grow(self, B, g, h, rows, cols, depth):
        G, H = g[rows].sum(), h[rows].sum()
        lam = self.reg_lambda
        leaf = ("leaf", -G / (H + lam))
        if depth >= self.max_depth or len(rows) < 2:
            return leaf
        nb = self._nb
        # гистограммы G и H по корзинам сразу для всех признаков
        flat = (B[np.ix_(rows, cols)] + np.arange(len(cols)) * nb).ravel()
        Gh = np.bincount(flat, np.repeat(g[rows], len(cols)), len(cols) * nb).reshape(len(cols), nb)
        Hh = np.bincount(flat, np.repeat(h[rows], len(cols)), len(cols) * nb).reshape(len(cols), nb)
        GL, HL = np.cumsum(Gh, 1)[:, :-1], np.cumsum(Hh, 1)[:, :-1]
        GR, HR = G - GL, H - HL
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)) - self.gamma
        gain[(HL < self.min_child_weight) | (HR < self.min_child_weight)] = -np.inf
        ci, k = np.unravel_index(np.argmax(gain), gain.shape)
        if not np.isfinite(gain[ci, k]) or gain[ci, k] <= 0:
            return leaf
        f = cols[ci]
        left = B[rows, f] <= k
        if left.all() or not left.any():
            return leaf
        return (f, self.edges_[f][k],
                self._grow(B, g, h, rows[left], cols, depth + 1),
                self._grow(B, g, h, rows[~left], cols, depth + 1))

    def _apply(self, tree, X):
        out = np.empty(len(X))
        stack = [(tree, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if node[0] == "leaf":
                out[rows] = node[1]
                continue
            f, thr, lt, rt = node
            m = X[rows, f] <= thr
            stack += [(lt, rows[m]), (rt, rows[~m])]
        return out

    def raw_predict(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.base_)
        for tree in self.trees_:
            F += self.learning_rate * self._apply(tree, X)
        return F

    def staged_raw(self, X):
        """Прогноз после каждого дерева (для графика)."""
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.base_)
        for tree in self.trees_:
            F = F + self.learning_rate * self._apply(tree, X)
            yield F


class NewtonBoostingRegressor(RegressorMixin, _Boosting):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_child_weight=1.0,
                 reg_lambda=1.0, gamma=0.0, subsample=1.0, colsample=1.0, max_bins=64,
                 loss="squared_error", huber_quantile=0.9, random_state=None):
        super().__init__(n_estimators, learning_rate, max_depth, min_child_weight, reg_lambda,
                         gamma, subsample, colsample, max_bins, random_state)
        self.loss = loss
        self.huber_quantile = huber_quantile

    def _prepare_y(self, y):
        return y.astype(float)

    def _start(self, y):
        return float(y.mean())

    def _grad_hess(self, y, F):
        r = F - y
        if self.loss == "huber":
            # большие остатки обрезаем
            delta = np.quantile(np.abs(r), self.huber_quantile)
            r = np.clip(r, -delta, delta)
        return r, np.ones_like(y)

    def predict(self, X):
        return self.raw_predict(X)


class NewtonBoostingClassifier(ClassifierMixin, _Boosting):
    def _prepare_y(self, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        return codes.astype(float)

    def _start(self, y):
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def _grad_hess(self, y, F):
        p = sigmoid(F)
        return p - y, np.maximum(p * (1 - p), 1e-12)

    def predict_proba(self, X):
        p = sigmoid(self.raw_predict(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.raw_predict(X) > 0).astype(int)]
