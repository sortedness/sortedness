"""Measures with one value per instance, and their global variant (EuroVis workshop paper).

In every function, ``X`` and ``X_`` are the same instances in two spaces, often the original data and its projection,
and ``i`` selects one instance (an index) or some of them (a list of indices) instead of all. The mean over a random
sample of instances estimates the mean over a large data set.
"""

from importlib.util import find_spec

import numpy as np
from joblib import Parallel, delayed
from numba import get_num_threads, njit, prange
from scipy.spatial.distance import pdist
from scipy.stats import kendalltau, weightedtau

from sortedness.evaluation.ordering import order_by, run_end, squared_distances
from sortedness.evaluation.weighted_tau import pair_counts, pairwise_sums, tau, weighted_taus

GPU_SIZE = 2000  # instances from which a GPU is faster than the processor
BLOCK_BYTES = 2**31  # memory of the two matrices with the distances or ranks of a block of instances


def sortedness(X, X_, i=None, symmetric=True, f=weightedtau, return_pvalues=False, n_jobs=None, **kwargs):
    """Agreement between the distances from each instance to all others in the two spaces.

    Parameters
    ----------
    symmetric : bool
        True: mean of the two directions. False: the nearest neighbors in ``X`` have the largest weights.
    f : callable
        Correlation function of SciPy, such as ``kendalltau``. The default is compiled and takes O(n log n) for each
        instance; other functions are called once for each instance.
    return_pvalues : bool
        Whether to return (value, p-value) pairs; ``weightedtau`` has no p-value (nan).
    n_jobs : int or None
        Parallel processes for other functions, as in joblib. The default function uses the threads of Numba.
    **kwargs
        Arguments of ``f``, such as the ``weigher`` of ``weightedtau``, a function of an array of ranks from zero.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.default_rng(0).normal(size=(12, 3))
    >>> sortedness(X, 2 * X).round(3).tolist()
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    """
    return _agreement(_distances, X, X_, i, symmetric, f, return_pvalues, n_jobs, kwargs)


def rsortedness(X, X_, i=None, symmetric=True, f=weightedtau, return_pvalues=False, n_jobs=None, **kwargs):
    """Reciprocal sortedness: agreement between the ranks of each instance as a neighbor of all others.

    Tied ranks are averaged and rounded. The parameters are those of ``sortedness``.
    """
    return _agreement(_reciprocal_ranks, X, X_, i, symmetric, f, return_pvalues, n_jobs, kwargs)


def pwsortedness(X, X_, i=None, symmetric=True, weigher=None, gpu=None):
    """Pairwise sortedness: weighted tau between all distances in the two spaces.

    The weight of the distance between two instances decreases with the sum of their squared distances to the instance
    of interest.

    Parameters
    ----------
    symmetric : bool
        True: mean of the weights by proximity in ``X`` and in ``X_``. False: only in ``X``.
    weigher : callable
        Function of an array of ranks from zero; hyperbolic by default.
    gpu : bool or None
        Whether to use a GPU with PyTorch; None uses it from 2000 instances, if they fit in its memory. The values are
        the same.

    Notes
    -----
    Each instance takes O(n**2) on average, and the memory grows with n**2: 1.5 GB for about 5000 instances.
    """
    columns, columns_, rows = _arrays(X, X_, i)
    counts = pair_counts(columns, columns_)
    weight = _weights(len(counts[0]), weigher)
    sums_of = _pairwise_sums(len(X), gpu)

    def taus(Y):
        sums = [
            np.full(len(rows), count[0] * weight.sum())  # without ties
            if (count == count[0]).all()
            else sums_of(Y, rows, count, weight)
            for count in counts
        ]
        return [tau(list(row)) for row in zip(*sums)]

    return _result(np.mean([taus(Y) for Y in ((columns, columns_) if symmetric else (columns,))], axis=0), i)


def global_pwsortedness(X, X_):
    """Global pairwise sortedness: Kendall's tau between all distances in the two spaces, and its p-value."""
    return kendalltau(pdist(X, "sqeuclidean"), pdist(X_, "sqeuclidean"))


def stress(X, X_, i=None):
    """Kruskal stress of each instance, after dividing its distances by the largest one."""
    columns, columns_, rows = _arrays(X, X_, i)
    return _result(_stress(columns, columns_, rows), i)


def trustworthiness(X, X_, k=5, i=None):
    """Trustworthiness of each instance: the absence of intruders among its ``k`` nearest neighbors in ``X_``."""
    columns, columns_, rows = _arrays(X, X_, i)
    return _result(1 - _excess(columns, columns_, rows, k) * 2 / (k * (2 * len(X) - 3 * k - 1)), i)


def continuity(X, X_, k=5, i=None):
    """Continuity of each instance: the presence in ``X_`` of its ``k`` nearest neighbors in ``X``."""
    return trustworthiness(X_, X, k, i)


def _arrays(X, X_, i):
    """The two spaces with one row per attribute, and the instances to evaluate."""
    X, X_ = (np.asarray(Y, dtype=np.float64) for Y in (X, X_))
    if X.ndim != 2 or X_.ndim != 2 or len(X) != len(X_) or len(X) < 2:
        raise ValueError(f"expected two matrices with the same instances, at least two: {X.shape} and {X_.shape}")
    if not (np.isfinite(X).all() and np.isfinite(X_).all()):
        raise ValueError("the values must be finite")
    get_num_threads()  # starts the threads of Numba: a compiled function from its cache can crash without them
    rows = np.atleast_1d(np.arange(len(X))[slice(None) if i is None else i])
    return np.ascontiguousarray(X.T), np.ascontiguousarray(X_.T), rows


def _result(values, i):
    return values[0] if np.ndim(i) == 0 and i is not None else values


def _weights(n, weigher):
    ranks = np.arange(n)
    return 1 / (1.0 + ranks) if weigher is None else np.asarray(weigher(ranks), dtype=np.float64)


def _pairwise_sums(n, gpu):
    if gpu is None and (n < GPU_SIZE or find_spec("torch") is None):
        gpu = False
    if gpu is not False:
        from sortedness.evaluation import weighted_tau_gpu

        if gpu or weighted_tau_gpu.fits(n):
            return weighted_tau_gpu.pairwise_sums
    return pairwise_sums


def _agreement(values_of, X, X_, i, symmetric, f, return_pvalues, n_jobs, kwargs):
    """``f`` between the values of each instance (its row of ``values_of``) in the two spaces."""
    columns, columns_, rows = _arrays(X, X_, i)
    compiled = f is weightedtau and kwargs.keys() <= {"weigher"} and not return_pvalues
    if compiled:
        weight = _weights(len(X) - 1, kwargs.get("weigher"))
    elif f is weightedtau:
        kwargs = {"rank": None, **kwargs}  # the first argument gives the weights

    def correlation(own, *pair):
        x, y = (-np.delete(values, own) for values in pair)  # SciPy gives the largest weights to the largest values
        return np.mean([f(*arguments, **kwargs) for arguments in ((x, y), (y, x))[: 1 + symmetric]], axis=0)

    results = []
    block_size = max(1, BLOCK_BYTES // (16 * len(X)))
    for start in range(0, len(rows), block_size):
        block = rows[start : start + block_size]
        values, values_ = values_of(columns, block), values_of(columns_, block)
        if compiled:
            results.append(weighted_taus(values, values_, block, weight, symmetric))
        else:
            pairs = np.array(Parallel(n_jobs)(delayed(correlation)(*row) for row in zip(block, values, values_)))
            results.append(pairs if return_pvalues else pairs[:, 0])
    return _result(np.concatenate(results), i)


@njit(parallel=True, cache=True)
def _distances(columns, rows):
    D = np.empty((len(rows), columns.shape[1]))
    for row in prange(len(rows)):
        D[row] = np.sqrt(squared_distances(columns, rows[row]))
    return D


@njit(parallel=True, cache=True)
def _reciprocal_ranks(columns, rows):
    """Rank of each of the ``rows`` among the neighbors of every instance, from one; tied ranks averaged and rounded."""
    n = columns.shape[1]
    ranks = np.empty((len(rows), n))
    for j in prange(n):
        d = squared_distances(columns, j)
        order = order_by(d, np.zeros(n, dtype=np.int64), False)
        rank = np.empty(n)
        start = 0
        while start < n:
            end = run_end(d, order, start, n)
            rank[order[start:end]] = np.rint((start + 1 + end) / 2)
            start = end
        ranks[:, j] = rank[rows]
    return ranks


@njit(parallel=True, cache=True)
def _stress(columns, columns_, rows):
    values = np.empty(len(rows))
    for row in prange(len(rows)):
        d, d_ = np.sqrt(squared_distances(columns, rows[row])), np.sqrt(squared_distances(columns_, rows[row]))
        d, d_ = d / d.max(), d_ / d_.max()
        values[row] = np.sqrt(((d - d_) ** 2).sum() / (d_**2).sum())
    return values


@njit(parallel=True, cache=True)
def _excess(columns, columns_, rows, k):
    """Sum of the ranks in ``X`` above ``k`` of the ``k`` nearest neighbors of each instance in ``columns_``."""
    values = np.zeros(len(rows))
    for row in prange(len(rows)):
        d, d_ = squared_distances(columns, rows[row]), squared_distances(columns_, rows[row])
        for neighbor in np.argsort(d_, kind="mergesort")[1 : k + 1]:
            rank = (d < d[neighbor]).sum() + ((d == d[neighbor]).sum() - 1) / 2  # zero is the instance itself
            values[row] += max(rank - k, 0)
    return values
