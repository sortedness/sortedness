"""One point that crosses all others on a line: when each measure reacts to a growing distortion."""

import numpy as np

from common import curves, plot_curves

N = 25

if __name__ == "__main__":
    positions = np.random.default_rng(4).uniform(0, 2 * N, N)
    positions[0] = 0
    X = np.column_stack([np.sort(positions), np.zeros(N)])
    offsets = np.arange(1, 2 * N + 1)

    def moved(offset):
        X_ = X.copy()
        X_[0, 0] = offset
        return X_

    table = curves(((X, moved(offset)) for offset in offsets), "Offset", offsets, summary=lambda values: values[0])
    plot_curves(table, "moving_point.pdf")
