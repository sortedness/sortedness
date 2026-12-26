# Experiments of the EuroVis workshop paper (2023)

Behavior of sortedness, reciprocal sortedness and pairwise sortedness next to trustworthiness and stress. Each script
saves its figures in the current directory:

| Script | Figure |
|---|---|
| `increasing_clusters.py` | exchange of two far clusters, by cluster size |
| `increasing_noise.py` | small random displacement of every point |
| `shuffling_points.py` | share of points moved to random positions: means and boxes |
| `moving_point.py` | one point that crosses all others on a line |

`shuffling_points.py` takes a minute or two, the others some seconds.

```bash
poetry run python experiments/paper2023-eurovis/moving_point.py
```
