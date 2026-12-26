"""Growing share of points moved to random positions: mean of each measure, and its distribution over the instances."""

import pandas as pd

from common import LOCAL_MEASURES, curves, plot_boxes, plot_curves, shuffled, uniform_points

XLABEL = "Shuffling Level (%)"
LEVELS = 0, 1.5625, 3.125, 4.6875, 6.25, 9.375, 12.5, 18.75, 25, 37.5, 50, 62.5, 75, 87.5, 100
BOX_LEVELS = 3.125, 6.25, 12.5, 25, 50, 100

if __name__ == "__main__":
    X = uniform_points(400)
    table = curves(((X, X_) for X_ in shuffled(X, LEVELS)), XLABEL, LEVELS)
    plot_curves(table, "shuffling_points.pdf", xlim=(-25, 105), ylim=(-0.4, 1.05))

    X = uniform_points(300)
    boxes = [
        pd.DataFrame({XLABEL: level, "Measure": name, "Value": measure(X, X_)})
        for level, X_ in zip(BOX_LEVELS, shuffled(X, BOX_LEVELS))
        for name, (measure, *_) in LOCAL_MEASURES.items()
    ]
    plot_boxes(pd.concat(boxes), XLABEL, "shuffling_points_boxes.pdf")
