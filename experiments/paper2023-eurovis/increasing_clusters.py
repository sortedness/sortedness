"""Exchange of the positions of two far clusters, for growing cluster sizes."""

import numpy as np

from common import curves, plot_curves

DISTANCE = 100_000
SIZES = 2, 4, 11, 25, 60  # geometric progression with ratio 2.35
SEED = 1

noise = np.random.default_rng(SEED).normal(size=(3, max(SIZES), 2))
centers = DISTANCE * np.array([[-1, 0], [0, 0], [1, 0]])


def pair(size):
    """Three clusters on a line, before and after the second and the third one change places."""
    clusters = [center + points[:size] for center, points in zip(centers, noise)]
    first, second, third = clusters
    shift = [DISTANCE, 0]
    return np.vstack(clusters), np.vstack([first, second + shift, third - shift])


if __name__ == "__main__":
    table = curves(map(pair, SIZES), "Cluster Size", SIZES)
    plot_curves(table, "increasing_clusters.pdf", logx=True, ylim=(-0.4, 1.05))
