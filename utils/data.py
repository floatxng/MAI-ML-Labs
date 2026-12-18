from pathlib import Path

import pandas as pd
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 2025


class Task:
    def __init__(self, name, title, clf, X, y):
        self.name = name
        self.title = title
        self.clf = clf
        self.metric = "roc_auc" if clf else "mae"
        self.scoring = "roc_auc" if clf else "neg_mean_absolute_error"
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=SEED, stratify=y if clf else None)
        # 5 фолдов x 2 повтора, один прогон CV на ~800 объектах слишком шумный
        if clf:
            self.folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
        else:
            self.folds = RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED)


def load_retina():
    df = pd.read_csv(DATA / "diabetic_retinopathy.csv")
    return Task("retina", "Ретинопатия", True, df.drop(columns="dr"), df["dr"])


def load_thermo():
    df = pd.read_csv(DATA / "infrared_thermography.csv")
    # в одной строке Distance = 79, это сантиметры, а не метры
    df.loc[df["Distance"] > 5, "Distance"] /= 100
    return Task("thermo", "Температура", False, df.drop(columns="aveOralM"), df["aveOralM"])
