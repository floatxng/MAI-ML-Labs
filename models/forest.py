import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .tree import TreeClassifier, TreeRegressor


def fit_one_tree(tree_cls, params, X, y, seed, bootstrap, max_samples):
    rng = np.random.default_rng(seed)
    n = len(X)
    if bootstrap:
        m = n if max_samples is None else max(1, int(round(max_samples * n)))
        rows = rng.integers(0, n, m)
    else:
        rows = np.arange(n)
    tree = tree_cls(random_state=int(rng.integers(2 ** 31 - 1)), **params)
    tree.fit(X[rows], y[rows])
    oob = np.setdiff1d(np.arange(n), rows)   # объекты, которые дерево не видело
    return tree, oob


class _Forest(BaseEstimator):
    def __init__(self, n_estimators=100, max_features="auto", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, bootstrap=True, max_samples=None, oob_score=False,
                 n_jobs=-1, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = self._prepare_y(np.asarray(y))
        mf = self.default_features if self.max_features == "auto" else self.max_features
        params = dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                      min_samples_leaf=self.min_samples_leaf, max_features=mf)
        seeds = np.random.default_rng(self.random_state).integers(0, 2 ** 31 - 1, self.n_estimators)
        out = Parallel(n_jobs=self.n_jobs)(
            delayed(fit_one_tree)(self.tree_cls, params, X, y, s, self.bootstrap, self.max_samples)
            for s in seeds)
        self.estimators_ = [t for t, _ in out]
        self.n_features_in_ = X.shape[1]
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        if self.oob_score and self.bootstrap:
            self._oob(X, y, out)
        return self


class ForestClassifier(ClassifierMixin, _Forest):
    tree_cls = TreeClassifier
    default_features = "sqrt"

    def _prepare_y(self, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        return codes

    def _tree_proba(self, tree, X):
        # в бутстрэп могли попасть не все классы
        proba = np.zeros((len(X), len(self.classes_)))
        proba[:, tree.classes_] = tree.predict_proba(X)
        return proba

    def _oob(self, X, y, out):
        acc = np.zeros((len(X), len(self.classes_)))
        for tree, rows in out:
            if len(rows):
                acc[rows] += self._tree_proba(tree, X[rows])
        seen = acc.sum(1) > 0
        self.oob_score_ = float((acc[seen].argmax(1) == y[seen]).mean())

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.mean([self._tree_proba(t, X) for t in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ForestRegressor(RegressorMixin, _Forest):
    tree_cls = TreeRegressor
    default_features = None   # как в sklearn - все признаки

    def _prepare_y(self, y):
        return y.astype(float)

    def _oob(self, X, y, out):
        s, c = np.zeros(len(X)), np.zeros(len(X))
        for tree, rows in out:
            if len(rows):
                s[rows] += tree.predict(X[rows])
                c[rows] += 1
        seen = c > 0
        pred = s[seen] / c[seen]
        self.oob_score_ = float(1 - ((y[seen] - pred) ** 2).sum() / ((y[seen] - y[seen].mean()) ** 2).sum())

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)
