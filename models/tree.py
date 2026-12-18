import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class Node:
    def __init__(self, value, samples):
        self.feature = None   # None - лист
        self.threshold = None
        self.left = None
        self.right = None
        self.value = value
        self.samples = samples


def n_features_to_try(max_features, d):
    if max_features is None:
        return d
    if max_features == "sqrt":
        return max(1, int(np.sqrt(d)))
    if max_features == "log2":
        return max(1, int(np.log2(d)))
    if isinstance(max_features, float):
        return max(1, int(max_features * d))
    return min(d, int(max_features))


class _Tree(BaseEstimator):
    def __init__(self, criterion=None, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        stats = self._stats(np.asarray(y))
        self._rng = np.random.default_rng(self.random_state)
        self._n = len(X)
        self._k = n_features_to_try(self.max_features, X.shape[1])
        self._imp = np.zeros(X.shape[1])
        self.depth_, self.n_leaves_ = 0, 0
        self.root_ = self._grow(X, stats, np.arange(len(X)), 0)
        total = self._imp.sum()
        self.feature_importances_ = self._imp / total if total > 0 else self._imp
        return self

    def _leaf(self, node):
        self.n_leaves_ += 1
        return node

    def _grow(self, X, stats, rows, depth):
        S = stats[rows].sum(0, keepdims=True)
        n = len(rows)
        node = Node(self._value(S[0], n), n)
        imp = self._impurity(S, np.array([n]))[0]
        self.depth_ = max(self.depth_, depth)
        if self.max_depth is not None and depth >= self.max_depth:
            return self._leaf(node)
        if n < self.min_samples_split or n < 2 * self.min_samples_leaf or imp <= 1e-12:
            return self._leaf(node)

        split = self._best_split(X[rows], stats[rows])
        if split is None:
            return self._leaf(node)
        f, thr, child_imp = split
        # как в sklearn: уменьшение неоднородности с весом n / n_total
        if n / self._n * (imp - child_imp) < self.min_impurity_decrease:
            return self._leaf(node)

        self._imp[f] += n * (imp - child_imp)
        left = X[rows, f] <= thr
        node.feature, node.threshold = f, thr
        node.left = self._grow(X, stats, rows[left], depth + 1)
        node.right = self._grow(X, stats, rows[~left], depth + 1)
        return node

    def _best_split(self, X, stats):
        n, d = X.shape
        if self._k >= d:
            features = np.arange(d)
        else:
            features = self._rng.choice(d, self._k, replace=False)
        total = stats.sum(0)
        n_left = np.arange(1, n)
        best = None
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            x = X[order, f]
            # суммы статистик слева для всех порогов сразу
            left = np.cumsum(stats[order], axis=0)[:-1]
            right = total - left
            ok = (x[1:] > x[:-1]) & (n_left >= self.min_samples_leaf) & (n - n_left >= self.min_samples_leaf)
            if not ok.any():
                continue
            cost = (n_left * self._impurity(left, n_left) + (n - n_left) * self._impurity(right, n - n_left)) / n
            cost[~ok] = np.inf
            i = int(np.argmin(cost))
            if best is None or cost[i] < best[2] - 1e-12:
                best = (int(f), (x[i] + x[i + 1]) / 2.0, float(cost[i]))
        return best

    def _predict_values(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty((len(X), len(self.root_.value)))
        stack = [(self.root_, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if node.feature is None or len(rows) == 0:
                out[rows] = node.value
                continue
            left = X[rows, node.feature] <= node.threshold
            stack.append((node.left, rows[left]))
            stack.append((node.right, rows[~left]))
        return out


class TreeClassifier(ClassifierMixin, _Tree):
    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        super().__init__(criterion, max_depth, min_samples_split, min_samples_leaf,
                         max_features, min_impurity_decrease, random_state)

    def _stats(self, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        return np.eye(len(self.classes_))[codes]

    def _impurity(self, S, n):
        p = S / np.asarray(n, float)[:, None]
        if self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
        return 1.0 - (p ** 2).sum(1)

    def _value(self, S, n):
        return S / n

    def predict_proba(self, X):
        return self._predict_values(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TreeRegressor(RegressorMixin, _Tree):
    def __init__(self, criterion="squared_error", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        super().__init__(criterion, max_depth, min_samples_split, min_samples_leaf,
                         max_features, min_impurity_decrease, random_state)

    def _stats(self, y):
        y = y.astype(float)
        return np.column_stack([y, y ** 2])

    def _impurity(self, S, n):
        n = np.asarray(n, float)
        return np.maximum(S[:, 1] / n - (S[:, 0] / n) ** 2, 0.0)

    def _value(self, S, n):
        return np.array([S[0] / n])

    def predict(self, X):
        return self._predict_values(X)[:, 0]
