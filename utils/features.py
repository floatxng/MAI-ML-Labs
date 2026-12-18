import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler

MA = ["ma_05", "ma_06", "ma_07", "ma_08", "ma_09", "ma_10"]
EX = [f"ex_{i}" for i in range(1, 9)]

AGE_YEARS = {"18-20": 19.0, "21-25": 23.0, "21-30": 25.5, "26-30": 28.0,
             "31-40": 35.5, "41-50": 45.5, "51-60": 55.5, ">60": 65.0}
CANTHI = ["T_RC1", "T_LC1", "RCC1", "LCC1", "canthiMax1", "canthi4Max1"]
FOREHEAD = ["T_FHCC1", "T_FHRC1", "T_FHLC1", "T_FHBC1", "T_FHTC1", "T_FH_Max1", "T_FHC_Max1"]
MOUTH = ["T_OR1", "T_OR_Max1"]


class RetinaFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, log_ex=False, ma_profile=False, ex_profile=False, drop_quality=False):
        self.log_ex = log_ex
        self.ma_profile = ma_profile
        self.ex_profile = ex_profile
        self.drop_quality = drop_quality

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.ma_profile:
            ma = X[MA].to_numpy(float)
            t = np.arange(6) - 2.5
            X["ma_mean"] = ma.mean(1)
            # наклон прямой по 6 порогам
            X["ma_slope"] = (ma - ma.mean(1, keepdims=True)) @ t / (t ** 2).sum()
            X["ma_reliable"] = X["ma_10"] / (X["ma_05"] + 1)
        if self.ex_profile:
            ex = X[EX].to_numpy(float)
            X["ex_total"] = ex.sum(1)
            X["ex_decay"] = np.log1p(ex[:, -1]) - np.log1p(ex[:, 0])
        if self.log_ex:
            cols = EX + (["ex_total"] if self.ex_profile else [])
            X[cols] = np.log1p(X[cols])
        if self.drop_quality:
            X = X.drop(columns="quality")
        return X


class ThermoFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, age_years=False, ambient=False, zones=False):
        self.age_years = age_years
        self.ambient = ambient
        self.zones = zones

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.age_years:
            X["Age"] = X["Age"].map(AGE_YEARS).astype(float)
        if self.ambient:
            for col in ["canthiMax1", "T_FH_Max1", "T_OR_Max1", "T_Max1"]:
                X[col + "_vs_air"] = X[col] - X["T_atm"]
        if self.zones:
            for name, cols in [("canthi", CANTHI), ("forehead", FOREHEAD), ("mouth", MOUTH)]:
                X[name + "_mean"] = X[cols].mean(1)
                X[name + "_spread"] = X[cols].max(1) - X[cols].min(1)
            X["canthi_minus_forehead"] = X["canthi_mean"] - X["forehead_mean"]
        return X


def preprocessing(task_name, scaler=None, onehot=False, **flags):
    if task_name == "retina":
        fe = RetinaFeatures(**flags)
    else:
        fe = ThermoFeatures(**flags)

    if scaler == "standard":
        scale = StandardScaler()
    elif scaler == "quantile":
        scale = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
    else:
        scale = "passthrough"
    num = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", scale)])

    if onehot:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat = Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", enc)])

    cols = ColumnTransformer([("num", num, make_column_selector(dtype_include=np.number)),
                              ("cat", cat, make_column_selector(dtype_exclude=np.number))],
                             verbose_feature_names_out=False)
    cols.set_output(transform="pandas")
    return Pipeline([("features", fe), ("columns", cols)])
