"""The expected values are those of the releases before 4.0."""

import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist, pdist
from scipy.stats import kendalltau, rankdata, weightedtau
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness as mean_trustworthiness

from sortedness import continuity, global_pwsortedness, pwsortedness, rsortedness, sortedness, stress, trustworthiness
from sortedness.evaluation import pointwise
from sortedness.evaluation.weighted_tau import partner_counts

LINE, REVERSED = np.arange(7)[:, None], np.array([0, 6, 5, 4, 3, 2, 1])[:, None]


def gaussian(mean):
    X = np.random.default_rng(0).multivariate_normal(mean, np.eye(2), size=12)
    return X, PCA(1).fit_transform(X)


@pytest.mark.parametrize("measure", [sortedness, rsortedness, pwsortedness, trustworthiness, continuity])
def test_perfect_projection(measure):
    X, _ = gaussian((1, 2))
    assert_allclose(measure(X, PCA(2).fit_transform(X)), 1)


def test_sortedness():
    X, projected = gaussian((1, 2))
    values = sortedness(X, projected)
    assert_allclose([values.min(), values.max()], [0.393463224666, 0.944810120534])
    assert_allclose(
        sortedness(LINE, REVERSED),
        [-1, 0.51956213, 0.81695345, 0.98180162, 0.98180162, 0.81695345, 0.51956213],
        atol=1e-8,
    )
    assert sortedness(LINE, REVERSED, 1, symmetric=False) == pytest.approx(0.422638894922)
    assert sortedness(REVERSED, LINE, 1, symmetric=False) == pytest.approx(0.616485374665)


def test_sortedness_with_kendalltau():
    X, projected = gaussian((1, 2))
    values = sortedness(X, projected, f=kendalltau, return_pvalues=True)
    assert_allclose(values[:3, 0], [0.56363636, 0.52727273, 0.81818182], atol=1e-8)
    assert values.shape == (12, 2)


def test_rsortedness():
    assert rsortedness(LINE, REVERSED, 1) == pytest.approx(0.544020048033)
    assert rsortedness(LINE, REVERSED, 1, symmetric=False) == pytest.approx(0.498125132865)


def test_pwsortedness():
    X, projected = gaussian((1, 12))
    values = pwsortedness(X, projected)
    assert_allclose([values.min(), values.mean(), values.max()], [0.649315577592, 0.753429143832, 0.834601601062])
    assert pwsortedness(X, projected, i=1, symmetric=False) == pytest.approx(0.730078995423)


def test_global_pwsortedness():
    X, projected = gaussian((1, 2))
    assert global_pwsortedness(X, projected).statistic == pytest.approx(0.7715617715617715)


def test_stress():
    X, projected = gaussian((1, 2))
    assert_allclose(stress(X, projected)[:3], [0.26748441, 0.31603101, 0.24636389], atol=1e-8)


def test_neighborhoods():
    X, projected = gaussian((1, 2))
    assert_allclose(trustworthiness(X, projected)[:3], [0.8, 0.75, 0.9])
    assert_allclose(continuity(X, projected)[:3], [0.95, 0.8, 0.95])
    assert trustworthiness(X, projected).mean() == pytest.approx(mean_trustworthiness(X, projected))


@pytest.mark.parametrize("measure", [sortedness, rsortedness, pwsortedness, stress, trustworthiness])
def test_some_instances(measure):
    X, projected = gaussian((1, 2))
    values = measure(X, projected)
    assert measure(X, projected, i=3) == pytest.approx(values[3])
    assert_allclose(measure(X, projected, i=[5, 3]), values[[5, 3]])


def test_weigher():
    X, projected = gaussian((1, 2))
    default = sortedness(X, projected, f=weightedtau)
    assert_allclose(sortedness(X, projected, weigher=lambda rank: 1 / (1 + rank)), default)
    linear = pwsortedness(X, projected, weigher=lambda rank: 100.0 - rank)
    assert not np.allclose(linear, pwsortedness(X, projected))


@pytest.mark.parametrize("n_values", [2, 30, 10**9])
@pytest.mark.parametrize("n", [1, 2, 31, 64, 65, 300])
def test_partner_counts(n, n_values):
    x, y = np.random.default_rng(n).integers(0, n_values, (2, n)).astype(float)
    counts, order, order_ = partner_counts(x, y, parallel=False)
    sign, sign_ = np.sign(x[:, None] - x), np.sign(y[:, None] - y)
    for count, expected in zip(counts, (sign * sign_, sign != 0, sign_ != 0)):
        np.testing.assert_array_equal(count, expected.sum(axis=1))
    for a, b, by in ((x, y, order), (y, x, order_)):
        np.testing.assert_array_equal(np.column_stack([a, b])[by], sorted(zip(a, b)))


@pytest.mark.parametrize("n_values", [3, 1000, 10**15])
def test_partner_counts_in_parallel(n_values):
    x, y = np.random.default_rng(0).integers(0, n_values, (2, 200_000)).astype(float)
    serial, parallel = (partner_counts(x, y, parallel) for parallel in (False, True))
    for a, b in zip((*serial[0], *serial[1:]), (*parallel[0], *parallel[1:])):
        np.testing.assert_array_equal(a, b)


def pwsortedness_with_scipy(X, X_, i):
    """The definition: one call of ``weightedtau`` for each space, with all pairs ranked by their proximity to ``i``."""
    first, second = np.triu_indices(len(X), 1)
    d, d_ = (cdist(Y[i : i + 1], Y, "sqeuclidean")[0] for Y in (X, X_))
    ranks = (rankdata(r[first] + r[second], method="ordinal") - 1 for r in (d, d_))
    return np.mean([weightedtau(-pdist(X), -pdist(X_), rank=rank).statistic for rank in ranks])


def data(kind, n):
    random = np.random.default_rng(0)
    X = random.normal(size=(n, 4))
    return {
        "continuous": (X, X[:, :2]),
        "ties": (random.integers(0, 4, (n, 3)), random.integers(0, 5, (n, 2))),
        "duplicates": (np.repeat(X[: n // 2], 2, axis=0), np.repeat(X[: n // 2, :2], 2, axis=0)),
        "outliers": (X * np.exp(3 * random.normal(size=(n, 1))), X[:, :2]),
    }[kind]


@pytest.mark.parametrize("kind", ["continuous", "ties", "duplicates", "outliers"])
def test_weighted_measures_equal_scipy(kind):
    X, X_ = data(kind, 300)  # enough pairs for several chunks
    assert_allclose(pwsortedness(X, X_, i=[0, 7]), [pwsortedness_with_scipy(X, X_, i) for i in (0, 7)])
    for measure in (sortedness, rsortedness):
        for symmetric in (True, False):
            by_scipy = measure(X, X_, symmetric=symmetric, return_pvalues=True)[:, 0]
            assert_allclose(measure(X, X_, symmetric=symmetric), by_scipy)


@pytest.mark.parametrize("kind", ["continuous", "ties", "duplicates", "outliers"])
def test_same_values_on_gpu(kind):
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("no GPU")
    X, X_ = data(kind, 300)
    assert_allclose(pwsortedness(X, X_, gpu=True), pwsortedness(X, X_, gpu=False))


@pytest.mark.parametrize("measure", [sortedness, rsortedness])
def test_blocks_of_instances(measure, monkeypatch):
    X, X_ = data("continuous", 60)
    expected = measure(X, X_)
    monkeypatch.setattr(pointwise, "BLOCK_BYTES", 7 * 16 * 60)
    assert_allclose(measure(X, X_), expected)


@pytest.mark.parametrize("measure", [sortedness, rsortedness, pwsortedness, stress, trustworthiness])
def test_invalid_arguments(measure):
    X, projected = gaussian((1, 2))
    for Y in (projected[:5], projected[:, 0], projected * np.nan):
        with pytest.raises(ValueError):
            measure(X, Y)
    with pytest.raises(IndexError):
        measure(X, projected, i=12)
    assert measure(X, projected, i=-1) == measure(X, projected, i=11)


@pytest.mark.parametrize("measure", [sortedness, rsortedness, pwsortedness, stress, trustworthiness])
def test_compiled_functions_from_the_cache(measure):
    """In a new process, no other function has started the threads."""
    code = "import numpy, sortedness; Z = numpy.arange(7)[:, None]"
    code += f"; print(sortedness.{measure.__name__}(Z, Z % 5)[0])"
    for _ in range(2):
        output = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True).stdout
        assert float(output) == pytest.approx(measure(LINE, LINE % 5)[0])
