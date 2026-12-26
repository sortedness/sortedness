# sortedness

[![test](https://github.com/sortedness/sortedness/actions/workflows/test.yml/badge.svg)](https://github.com/sortedness/sortedness/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/sortedness)](https://pypi.org/project/sortedness)
[![documentation](https://img.shields.io/badge/doc-API-a0a0a0.svg)](https://sortedness.github.io/sortedness)
[![license: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/513273889.svg)](https://zenodo.org/badge/latestdoi/513273889)

`sortedness` is the level of agreement between two points regarding how they rank all remaining points in a dataset.
It is valid even for points from different spaces, which allows measuring the quality of data transformations, often
dimensionality reduction.

```bash
pip install git+https://github.com/sortedness/sortedness
```

```python
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sortedness import sortedness

X = load_digits().data
projection = PCA(2).fit_transform(X)
sortedness(X, projection)  # one value for each instance, from -1 to 1
sortedness(X, projection).mean()  # one value for the projection
```

| Function | Value |
|---|---|
| `sortedness` | agreement of the distances from each instance to all others |
| `rsortedness` | the same for the ranks of each instance as a neighbor of all others (reciprocal) |
| `pwsortedness` | agreement of all distances, weighted by their proximity to each instance (pairwise) |
| `global_pwsortedness` | agreement of all distances, one value |
| `trustworthiness`, `continuity`, `stress` | the usual measures, for each instance |

## Large data

The measures are compiled, use all processor cores and, except for the pairwise ones, do not store the distances between
all instances. The first call of a function compiles it, which takes some seconds. `pwsortedness` compares all pairs of distances for each instance; for many instances, it uses a GPU if
PyTorch finds one (`pip install "sortedness[gpu] @ git+https://github.com/sortedness/sortedness"`).

The mean over a random sample of instances is an estimate of the mean over all of them:

```python
import numpy as np

sample = np.random.default_rng(0).choice(len(X), 200, replace=False)
sortedness(X, projection, i=sample).mean()
```

## Paper

D. Pereira-Santos, T. T. A. T. Neves, A. C. P. L. F. de Carvalho and F. V. Paulovich. *Nonparametric Dimensionality
Reduction Quality Assessment based on Sortedness of Unrestricted Neighborhood*. EuroVis Workshop on Visual Analytics
(EuroVA), 2023. [doi:10.2312/eurova.20231093](https://doi.org/10.2312/eurova.20231093)

The code of its experiments is in [`experiments/paper2023-eurovis`](experiments/paper2023-eurovis).

## Development

```bash
git clone https://github.com/sortedness/sortedness
cd sortedness
poetry install                     # add --with experiments to run the experiments
poetry run pytest
poetry run ruff check
poetry run pdoc sortedness -o docs --no-search
```
