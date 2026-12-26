"""Measures, data and plots shared by the experiments."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from sortedness import global_pwsortedness, pwsortedness, rsortedness, sortedness, stress, trustworthiness

K = 5
FONT_SIZE = 35


def neighborhood(X, X_):
    """Trustworthiness, or zero if it is not defined for so few instances."""
    return trustworthiness(X, X_, K) if K < len(X) / 2 else np.zeros(len(X))


LOCAL_MEASURES = {  # one value per instance: function, line style, width and color
    "$T_5$ trustworthiness": (neighborhood, "dotted", 1.5, "blue"),
    r"$\overline{\lambda}_{\tau_w}$ reciprocal": (rsortedness, "dotted", 3, "orange"),
    r"$\lambda_{\tau_w}$ sortedness": (sortedness, "dotted", 3, "black"),
    r"$\Lambda_{\tau_w}$ pairwise": (pwsortedness, "-.", 3, "red"),
    r"$1-\sigma_1$ metric stress": (lambda X, X_: 1 - stress(X, X_), "dashed", 1.5, "brown"),
}
GLOBAL_MEASURES = {
    r"$\Lambda_{\tau_1}$ pairwise (global)": (
        lambda X, X_: global_pwsortedness(X, X_).statistic,
        "dashed",
        3,
        "purple",
    ),
}


def uniform_points(n, size=100, seed=4):
    random = np.random.default_rng(seed)
    return np.column_stack([random.uniform(0, size, n), random.uniform(0, size, n)])


def shuffled(X, percentages, seed=0):
    """Copies of ``X`` where a percentage of the points moves to uniform positions; the same points move first."""
    random = np.random.default_rng(seed)
    order = random.permutation(len(X))
    replacement = random.uniform(X.min(axis=0), X.max(axis=0), X.shape)
    for percentage in percentages:
        moved = order[: int(len(X) * percentage // 100)]
        X_ = X.copy()
        X_[moved] = replacement[moved]
        yield X_


def curves(pairs, xlabel, x, summary=np.mean):
    """Every measure of each pair (original, projection); ``summary`` reduces the values of the instances to one."""
    rows = [
        {name: summary(measure(X, X_)) for name, (measure, *_) in LOCAL_MEASURES.items()}
        | {name: measure(X, X_) for name, (measure, *_) in GLOBAL_MEASURES.items()}
        for X, X_ in pairs
    ]
    return pd.DataFrame(rows, index=pd.Index(x, name=xlabel))


def plot_curves(table, file, logx=False, **limits):
    """Save one line per measure."""
    _, axes = _figure()
    for name, (_, style, width, color) in (LOCAL_MEASURES | GLOBAL_MEASURES).items():
        axes.plot(table.index, table[name], linestyle=style, linewidth=width, color=color, label=name)
    axes.set(xlabel=table.index.name, xscale="log" if logx else "linear", **limits)
    axes.xaxis.set_minor_formatter(NullFormatter())
    _save(axes, file)


def plot_boxes(table, x, file):
    """Save one box per measure for each value of the column ``x``."""
    import seaborn as sns

    _, axes = _figure()
    colors = [color for *_, color in LOCAL_MEASURES.values()]
    sns.boxplot(table, x=x, y="Value", hue="Measure", palette=colors, width=0.7, ax=axes)
    axes.set_ylabel("")
    _save(axes, file)


def _figure():
    plt.rcParams["font.size"] = FONT_SIZE
    return plt.subplots(figsize=(15, 9), layout="constrained")


def _save(axes, file):
    axes.grid()
    axes.legend(loc="lower left", fontsize=0.6 * FONT_SIZE)
    axes.figure.savefig(file)
    plt.close(axes.figure)
