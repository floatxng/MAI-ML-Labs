"""Загрузка данных, разбиение на train/test, кросс-валидация и препроцессинг.

Классификация: Diabetic Retinopathy Debrecen, UCI id=329 — есть ли у пациента признаки
диабетической ретинопатии по признакам, извлечённым из снимка глазного дна.
Регрессия: Infrared Thermography Temperature, UCI id=925 — оценка температуры тела
(оральная температура aveOralM, °C) по данным бесконтактного ИК-термографа.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 7

TASK_NAMES = {
    "clf": "Diabetic Retinopathy Debrecen — наличие ретинопатии (классификация)",
    "reg": "Infrared Thermography — оральная температура, °C (регрессия)",
}
# Метрика для подбора гипотез/гиперпараметров на кросс-валидации
SCORING = {"clf": "roc_auc", "reg": "neg_mean_absolute_error"}
# Основная метрика на тесте и направление «лучше»
MAIN_METRIC = {"clf": ("roc_auc", "max"), "reg": ("mae", "min")}

MA_COLS = [f"ma_{a}" for a in ["05", "06", "07", "08", "09", "10"]]
EX_COLS = [f"ex_{i}" for i in range(1, 9)]
CAT_COLS = ["Gender", "Age", "Ethnicity"]
AGE_MID = {"18-20": 19, "21-25": 23, "21-30": 25.5, "26-30": 28, "31-40": 35.5,
           "41-50": 45.5, "51-60": 55.5, ">60": 65}

# Флаги препроцессинга (гипотезы). Все False = бейзлайн.
PREP_FLAGS = {
    "clf": {
        "scale": "стандартизация признаков (StandardScaler)",
        "log": "log1p-преобразование сильно скошенных признаков экссудатов ex_1…ex_8",
        "fe": "агрегаты: среднее число микроаневризм, их «падение» по порогам, сумма и доля экссудатов",
    },
    "reg": {
        "scale": "стандартизация признаков (StandardScaler)",
        "onehot": "one-hot кодирование пола/возраста/этноса вместо порядкового кодирования",
        "fe": "новые признаки: возраст числом, перепады температур лица относительно воздуха, средние по зонам",
    },
}


def load_clf():
    """1151 снимок, 19 признаков; dr = 1 — признаки ретинопатии (53%). Стратифицированный сплит 80/20."""
    df = pd.read_csv(DATA_DIR / "diabetic_retinopathy.csv")
    X, y = df.drop(columns=["dr"]), df["dr"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def load_reg():
    """1020 человек, 33 признака (погода в помещении, демография, температуры зон лица)."""
    df = pd.read_csv(DATA_DIR / "infrared_thermography.csv")
    X, y = df.drop(columns=["aveOralM"]), df["aveOralM"]
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def load(task):
    return load_clf() if task == "clf" else load_reg()


def get_cv(task, X_train=None):
    """5-fold кросс-валидация (стратифицированная для классификации)."""
    if task == "clf":
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Преобразования признаков на уровне DataFrame."""

    def __init__(self, task="clf", log=False, fe=False):
        self.task = task
        self.log = log
        self.fe = fe

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.task == "clf":
            if self.fe:
                X["ma_mean"] = X[MA_COLS].mean(axis=1)
                X["ma_drop"] = X["ma_05"] - X["ma_10"]
                X["ex_sum"] = X[EX_COLS].sum(axis=1)
                X["ex_hi_share"] = X[EX_COLS[4:]].sum(axis=1) / (X["ex_sum"] + 1e-6)
            if self.log:
                cols = EX_COLS + (["ex_sum"] if self.fe else [])
                X[cols] = np.log1p(X[cols])
        else:
            if self.fe:
                X["age_num"] = X["Age"].map(AGE_MID)
                X["max_minus_atm"] = X["T_Max1"] - X["T_atm"]
                X["or_minus_atm"] = X["T_OR1"] - X["T_atm"]
                X["canthi_minus_fh"] = X["canthiMax1"] - X["T_FH_Max1"]
                X["canthi_mean"] = X[["T_RC1", "T_LC1", "RCC1", "LCC1"]].mean(axis=1)
                X["fh_mean"] = X[["T_FHCC1", "T_FHRC1", "T_FHLC1", "T_FHBC1", "T_FHTC1"]].mean(axis=1)
        return X


def num_cols(X):
    return [c for c in X.columns if is_numeric_dtype(X[c])]


def cat_cols(X):
    return [c for c in X.columns if not is_numeric_dtype(X[c])]


def make_preprocessor(task, scale=False, log=False, fe=False, onehot=False):
    """Препроцессинг. Бейзлайн (все флаги False): медианное заполнение пропусков
    и порядковое кодирование категорий — минимум, без которого sklearn не обучится."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler() if scale else "passthrough")])
    enc = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if onehot
           else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", enc)])
    ct = ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)],
                           verbose_feature_names_out=False)
    return Pipeline([("features", FeatureBuilder(task, log=log, fe=fe)), ("ct", ct)])
