import json
import time

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from .data import ROOT, SEED
from .features import preprocessing

RESULTS = ROOT / "results"
CLF_METRICS = ["roc_auc", "recall", "precision", "f1", "accuracy", "brier"]
REG_METRICS = ["mae", "rmse", "r2", "within_tol"]
LOWER_BETTER = ["brier", "mae", "rmse", "fit_s"]


def build(task, cfg, model_fn):
    """cfg = {"prep": {...}, "model": {...}}"""
    prep = preprocessing(task.name, **cfg.get("prep", {}))
    return Pipeline([("prep", prep), ("model", model_fn(task, cfg.get("model", {})))])


def add(cfg, change):
    return {"prep": {**cfg.get("prep", {}), **change.get("prep", {})},
            "model": {**cfg.get("model", {}), **change.get("model", {})}}


def scores(task, y_pred):
    y = task.y_test
    if task.clf:
        label = (y_pred >= 0.5).astype(int)
        return {"roc_auc": skm.roc_auc_score(y, y_pred),
                "recall": skm.recall_score(y, label),
                "precision": skm.precision_score(y, label, zero_division=0),
                "f1": skm.f1_score(y, label),
                "accuracy": skm.accuracy_score(y, label),
                "brier": skm.brier_score_loss(y, y_pred)}
    err = np.abs(y.to_numpy() - y_pred)
    return {"mae": err.mean(),
            "rmse": np.sqrt((err ** 2).mean()),
            "r2": skm.r2_score(y, y_pred),
            "within_tol": (err <= 0.25).mean()}   # попали в +-0.25 градуса


def test(task, pipe):
    """Обучает на train, возвращает метрики на test и прогнозы."""
    start = time.perf_counter()
    pipe.fit(task.X_train, task.y_train)
    fit_s = time.perf_counter() - start
    if task.clf:
        pred = pipe.predict_proba(task.X_test)[:, 1]
    else:
        pred = pipe.predict(task.X_test)
    res = {k: float(v) for k, v in scores(task, pred).items()}
    res["fit_s"] = fit_s
    return res, pred


def cv(task, pipe):
    s = cross_val_score(pipe, task.X_train, task.y_train, cv=task.folds, scoring=task.scoring, n_jobs=-1)
    return s if task.clf else -s


def gain(task, new, old):
    # > 0 значит стало лучше (для MAE - меньше)
    return new - old if task.clf else old - new


def ablation(task, model_fn, base, hyps):
    """Каждую гипотезу отдельно добавляем к бейзлайну и сравниваем на одних и тех же фолдах."""
    ref = cv(task, build(task, base, model_fn))
    rows = [{"гипотеза": "бейзлайн", "CV": ref.mean(), "std": ref.std(), "выигрыш": 0.0,
             "фолдов лучше": np.nan, "берём": ""}]
    for name, change in hyps.items():
        s = cv(task, build(task, add(base, change), model_fn))
        g = gain(task, s, ref)
        ok = g.mean() > 0 and (g > 0).mean() >= 0.6
        rows.append({"гипотеза": name, "CV": s.mean(), "std": s.std(), "выигрыш": g.mean(),
                     "фолдов лучше": (g > 0).mean(), "берём": "да" if ok else "нет"})
    return pd.DataFrame(rows).set_index("гипотеза")


def combine(task, model_fn, base, table, hyps):
    """Добавляем хорошие гипотезы по очереди (сначала самые сильные), оставляем если стало лучше."""
    good = table[table["берём"] == "да"].sort_values("выигрыш", ascending=False).index
    cfg, cur = base, cv(task, build(task, base, model_fn))
    used, kept, log = set(), [], []
    for name in good:
        change = hyps[name]
        keys = {(part, k) for part in change for k in change[part]}
        if keys & used:
            # например два разных scaler - берём тот, что сильнее
            log.append({"гипотеза": name, "CV": np.nan, "выигрыш": np.nan, "итог": "конфликт"})
            continue
        new_cfg = add(cfg, change)
        s = cv(task, build(task, new_cfg, model_fn))
        g = gain(task, s, cur).mean()
        log.append({"гипотеза": name, "CV": s.mean(), "выигрыш": g, "итог": "оставили" if g > 0 else "убрали"})
        if g > 0:
            cfg, cur = new_cfg, s
            used |= keys
            kept.append(name)
    return cfg, kept, pd.DataFrame(log)


def tune(task, model_fn, cfg, space, n_iter):
    search = RandomizedSearchCV(build(task, cfg, model_fn), {"model__" + k: v for k, v in space.items()},
                                n_iter=n_iter, cv=task.folds, scoring=task.scoring, n_jobs=-1,
                                random_state=SEED, refit=False)
    search.fit(task.X_train, task.y_train)
    best = {k.replace("model__", ""): to_python(v) for k, v in search.best_params_.items()}
    best_score = search.best_score_ if task.clf else -search.best_score_
    return add(cfg, {"model": best}), best_score, search


def show_cfg(cfg):
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    parts = [f"{k}={fmt(v)}" for k, v in cfg.get("prep", {}).items() if v]
    parts += [f"{k}={fmt(v)}" for k, v in cfg.get("model", {}).items()]
    return ", ".join(parts) or "по умолчанию"


def side_by_side(task, a, b, names):
    cols = (CLF_METRICS if task.clf else REG_METRICS) + ["fit_s"]
    df = pd.DataFrame({names[0]: [a[c] for c in cols], names[1]: [b[c] for c in cols]}, index=cols)
    df["разница"] = df[names[1]] - df[names[0]]
    return df.round(4)


def to_python(v):
    if isinstance(v, dict):
        return {str(k): to_python(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_python(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def save(lab, algorithm, tasks, results, preds, info):
    """results[(task, variant)] = метрики, preds[(task, variant)] = прогнозы на test."""
    y_test = {t.name: t.y_test for t in tasks}
    RESULTS.mkdir(exist_ok=True)
    rows = [{"lab": lab, "algorithm": algorithm, "task": t, "variant": v, **m} for (t, v), m in results.items()]
    p = []
    for (t, v), pred in preds.items():
        y = y_test[t]
        p.append(pd.DataFrame({"lab": lab, "task": t, "variant": v, "row": y.index,
                               "y_true": y.to_numpy(), "y_pred": pred}))

    for name, new in [("metrics.csv", pd.DataFrame(rows)), ("predictions.csv", pd.concat(p))]:
        path = RESULTS / name
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["lab"])
        out = pd.concat([old[old["lab"] != lab], new], ignore_index=True)
        if name == "metrics.csv":
            out = out.sort_values(["lab", "task"], kind="stable")
        out.to_csv(path, index=False, float_format="%.6f")

    path = RESULTS / "setups.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    stored[str(lab)] = {"algorithm": algorithm}
    for t, d in info.items():
        stored[str(lab)][t] = to_python(d)
    path.write_text(json.dumps(stored, ensure_ascii=False, indent=1), encoding="utf-8")
