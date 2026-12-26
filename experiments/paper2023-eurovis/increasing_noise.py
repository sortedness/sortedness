"""Growing displacement of every point in a fixed random direction."""

import numpy as np

from common import curves, plot_curves, uniform_points

STEP = 0.001
N_STEPS = 1000

if __name__ == "__main__":
    X = uniform_points(17)
    displacement = np.random.default_rng(0).normal(0, STEP, X.shape).clip(-STEP, STEP)
    steps = np.arange(N_STEPS)
    table = curves(((X, X + step * displacement) for step in steps), "Noise Amplitude", (steps + 1) * STEP)
    plot_curves(table, "increasing_noise.pdf", logx=True, xlim=(0.009, 0.602), ylim=(0.995, 1.0001))
