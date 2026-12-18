import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve


def check_plots(pipe, task, title=""):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    if task.clf:
        p = pipe.predict_proba(task.X_test)[:, 1]
        fpr, tpr, _ = roc_curve(task.y_test, p)
        ax[0].plot(fpr, tpr)
        ax[0].plot([0, 1], [0, 1], "k:")
        ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC-кривая")
        frac, mean_p = calibration_curve(task.y_test, p, n_bins=8, strategy="quantile")
        ax[1].plot(mean_p, frac, "o-")
        ax[1].plot([0, 1], [0, 1], "k:")
        ax[1].set(xlabel="предсказанная вероятность", ylabel="доля больных", title="Калибровка")
    else:
        pred = pipe.predict(task.X_test)
        y = task.y_test.to_numpy()
        ax[0].scatter(y, pred, s=8, alpha=0.5)
        lim = np.array([min(y.min(), pred.min()), max(y.max(), pred.max())])
        ax[0].plot(lim, lim, "k:")
        ax[0].fill_between(lim, lim - 0.25, lim + 0.25, alpha=0.15)
        ax[0].set(xlabel="факт, °C", ylabel="прогноз, °C", title="Прогноз и факт (полоса ±0.25)")
        bins = pd.cut(y, [-np.inf, 36.6, 37.0, 37.4, np.inf], labels=["<36.6", "36.6-37.0", "37.0-37.4", ">=37.4"])
        pd.Series(np.abs(y - pred)).groupby(bins, observed=False).mean().plot.bar(ax=ax[1], rot=0)
        ax[1].set(xlabel="температура", ylabel="MAE, °C", title="Ошибка по диапазонам")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
