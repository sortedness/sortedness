"""Weighted Kendall's tau with additive weights, for many instances at once.

The weight of a pair is the sum of the weights of its two elements, as in ``scipy.stats.weightedtau``. Every sum over
pairs is then a sum over elements of the weight times a count of partners. The counts do not depend on the weights:
pairwise sortedness finds them once and shares them between all instances.

The code is written for speed: sorts and counts work on pieces that fit in the cache of a processor.
"""

import numpy as np
from numba import njit, prange

from sortedness.evaluation.ordering import order_by, order_rank, smaller_before, sort_together, squared_distances

CHUNK = 2**14  # pairs of instances ranked at a time
LARGEST_BUCKET = 32  # pairs; a chunk with a larger bucket is sorted in another way


@njit(parallel=True, cache=True)
def weighted_taus(D, D_, own, weight, symmetric):
    """Weighted tau between the rows of two matrices, each without the element ``own[row]``.

    The smallest values of ``D`` have the first weights; if ``symmetric``, the result is the mean with the tau where the
    smallest values of ``D_`` have them.
    """
    taus = np.empty(len(D))
    for row in prange(len(D)):
        others = np.delete(np.arange(D.shape[1]), own[row])
        counts, order, order_ = partner_counts(D[row][others], D_[row][others], False)
        taus[row] = tau([_weighted_sum(count, order, weight) for count in counts])
        if symmetric:
            taus[row] = (taus[row] + tau([_weighted_sum(count, order_, weight) for count in counts])) / 2
    return taus


@njit(cache=True)
def tau(sums):
    """Weighted tau from the weighted sums of the three counts of ``partner_counts``."""
    agreement, untied, untied_ = sums
    if untied == 0 or untied_ == 0:
        return np.nan
    return min(1.0, max(-1.0, agreement / np.sqrt(untied) / np.sqrt(untied_)))


@njit(cache=True)
def _weighted_sum(count, order, weight):
    total = 0.0
    for position in range(len(order)):
        total += weight[position] * count[order[position]]
    return total


@njit(cache=True)
def partner_counts(x, y, parallel):
    """Partners of each element, and the orders of the elements by (x, y) and by (y, x).

    The counts are the concordant minus the discordant partners, those not tied in ``x`` and those not tied in ``y``.
    """
    n = len(x)
    none = np.zeros(n, dtype=np.int64)
    order_ = order_by(y, none, parallel)
    lower_, higher_ = _outside_ties(y, order_)
    if (lower_ + higher_ < n - 1).any():
        order_ = order_by(y, order_rank(order_by(x, none, parallel)), parallel)
    rank_ = order_rank(order_)
    order = order_by(x, rank_, parallel)
    both_before = smaller_before(rank_[order], parallel)  # partners before the element in both orders
    agreement = np.empty(n, dtype=np.int32)
    untied, untied_ = np.empty_like(agreement), np.empty_like(agreement)
    start = 0
    while start < n:
        end = start + 1
        while end < n and x[order[end]] == x[order[start]]:
            end += 1
        first = start
        while first < end:  # elements with the same x and y
            last = first + 1
            while last < end and y[order[last]] == y[order[first]]:
                last += 1
            for position in range(first, last):
                i = order[position]
                tied_before = position - first
                lower_before = both_before[position] - position - rank_[i] + tied_before + start + lower_[i]
                equal_before = rank_[i] - tied_before - lower_[i]
                higher_before = start - lower_before - equal_before
                in_tie = (first - start) - (end - last)  # lower minus higher partners tied in x
                agreement[i] = 2 * (lower_before - higher_before) + higher_[i] - lower_[i] + in_tie
                untied[i] = n - (end - start)
                untied_[i] = lower_[i] + higher_[i]
            first = last
        start = end
    return (agreement, untied, untied_), order, order_


@njit(cache=True)
def _outside_ties(values, order):
    """Number of lower and of higher values than each value."""
    n = len(order)
    lower, higher = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and values[order[end]] == values[order[start]]:
            end += 1
        for position in range(start, end):
            lower[order[position]], higher[order[position]] = start, n - end
        start = end
    return lower, higher


@njit(cache=True)
def pair_counts(columns, columns_):
    """Counts of ``partner_counts`` for the distances between instances, in the order of the pairs of ``pdist``."""
    return partner_counts(_distances_of_pairs(columns), _distances_of_pairs(columns_), True)[0]


@njit(parallel=True, cache=True)
def _distances_of_pairs(columns):
    n = columns.shape[1]
    distances = np.empty(n * (n - 1) // 2)
    for i in prange(n):
        first = i * (2 * n - i - 1) // 2
        distances[first : first + n - 1 - i] = np.sqrt(squared_distances(columns, i)[i + 1 :])
    return distances


@njit(parallel=True, cache=True)
def pairwise_sums(columns, rows, count, weight):
    """Weighted sum of the ``count`` of all pairs, for each instance in ``rows``.

    The first weights go to the pairs with the smallest sum of squared distances to the instance.
    """
    square = _square(count, columns.shape[1])
    sums = np.empty(len(rows))
    for row in prange(len(rows)):
        sums[row] = _sum_by_proximity(squared_distances(columns, rows[row]), square, weight)
    return sums


@njit(parallel=True, cache=True)
def _square(count, n):
    square = np.zeros((n, n), dtype=np.int32)
    for row in prange(n):
        i = np.int64(row)
        for j in range(n):
            if i != j:
                a, b = min(i, j), max(i, j)
                square[i, j] = count[a * (2 * n - a - 1) // 2 + b - a - 1]
    return square


@njit(cache=True)
def _sum_by_proximity(d, count, weight):
    """Weighted sum over all pairs, ranked by ``d[i] + d[j]`` and then by index.

    With ``d`` sorted, the sums ``d[i] + d[j]`` increase along each row, and the pairs up to a limit are the next ones
    of every row. The pairs are ranked in chunks of increasing sums, without a list of all of them.
    """
    n = len(d)
    instance = np.argsort(d, kind="mergesort")
    d = d[instance]
    count_by_row = _upper_triangle(count, instance)
    begin, end = np.arange(1, n + 1), np.arange(1, n + 1)
    result, rank, low = 0.0, 0, d[0] + d[1]
    for limit in _limits(d):
        n_rows = size = 0
        while n_rows < n - 1 and d[n_rows] + d[n_rows + 1] < limit:
            column = end[n_rows]
            while column < n and d[n_rows] + d[column] < limit:
                column += 1
            end[n_rows] = column
            size += column - begin[n_rows]
            n_rows += 1
        if size == 0:
            continue
        chunk_weight = weight[rank : rank + size]
        high = min(limit, d[-2] + d[-1])
        chunk_sum, valid = _sum_of_chunk(d, count_by_row, chunk_weight, begin[:n_rows], end[:n_rows], low, high)
        if not valid:
            chunk_sum = _sum_of_chunk_with_ties(d, instance, count, chunk_weight, begin[:n_rows], end[:n_rows])
        result += chunk_sum
        begin[:n_rows] = end[:n_rows]
        rank, low = rank + size, limit
    return result


@njit(cache=True)
def _upper_triangle(square, instance):
    """Elements above the diagonal, row by row, after sorting the rows and the columns."""
    n = len(square)
    triangle = np.empty(n * (n - 1) // 2, dtype=np.int32)
    filled = 0
    for row in range(n - 1):
        own = square[instance[row]]
        for column in range(row + 1, n):
            triangle[filled] = own[instance[column]]
            filled += 1
    return triangle


@njit(cache=True)
def _sum_of_chunk(d, count_by_row, weight, begin, end, low, high):
    """Weighted sum of the pairs in the columns ``begin`` to ``end`` of each row, and whether it is valid.

    One bucket per pair on average, then an insertion sort. Equal sums or a large bucket make the result invalid.
    """
    n, size = len(d), len(weight)
    total, value, bucket = np.empty(size), np.empty(size, dtype=np.int32), np.empty(size, dtype=np.int32)
    free = np.zeros(size + 2, dtype=np.int32)
    scale = (size - 1) / (high - low) if high > low else 0.0
    filled = 0
    for row in range(len(begin)):
        n_columns, first = end[row] - begin[row], row * (2 * n - row - 1) // 2 - row - 1 + begin[row]
        own, others, counts = d[row], d[begin[row] : end[row]], count_by_row[first : first + n_columns]
        totals, values = total[filled : filled + n_columns], value[filled : filled + n_columns]
        buckets = bucket[filled : filled + n_columns]
        for column in range(n_columns):
            totals[column] = own + others[column]
            values[column] = counts[column]
            buckets[column] = np.int32((totals[column] - low) * scale)
            free[buckets[column] + 1] += 1
        filled += n_columns
    if free.max() > LARGEST_BUCKET:
        return 0.0, False
    for b in range(size + 1):
        free[b + 1] += free[b]
    total_at, value_at = np.empty_like(total), np.empty_like(value)
    for i in range(size):
        slot = free[bucket[i]]
        free[bucket[i]] = slot + 1
        total_at[slot], value_at[slot] = total[i], value[i]
    for position in range(1, size):
        own = total_at[position]
        if total_at[position - 1] > own:
            own_value, slot = value_at[position], position
            while slot > 0 and total_at[slot - 1] > own:
                total_at[slot], value_at[slot] = total_at[slot - 1], value_at[slot - 1]
                slot -= 1
            total_at[slot], value_at[slot] = own, own_value
    result, n_ties = weight[0] * value_at[0], 0
    for position in range(1, size):
        result += weight[position] * value_at[position]
        n_ties += total_at[position] == total_at[position - 1]
    return result, n_ties == 0


@njit(cache=True)
def _sum_of_chunk_with_ties(d, instance, count, weight, begin, end):
    """The same sum, for any chunk: equal sums are ranked by the index of the pair."""
    n, size = len(d), len(weight)
    total, pair, value = np.empty(size), np.empty(size, dtype=np.int64), np.empty(size, dtype=np.int32)
    filled = 0
    for row in range(len(begin)):
        i = instance[row]
        for column in range(begin[row], end[row]):
            j = instance[column]
            total[filled], value[filled] = d[row] + d[column], count[i, j]
            pair[filled] = min(i, j) * n + max(i, j)
            filled += 1
    return (weight * sort_together(total, pair, value)).sum()


@njit(cache=True)
def _limits(d):
    """Increasing limits that split the sums of two elements of the sorted ``d`` into chunks of about equal size."""
    n = len(d)
    n_chunks = n * (n - 1) // 2 // max(CHUNK, 8 * n)
    if n_chunks < 2:
        return np.array([np.inf])
    grid = d[np.linspace(0, n - 1, int(8 * np.sqrt(n_chunks))).astype(np.int64)]
    sums = np.sort(np.array([grid[i] + grid[j] for i in range(len(grid)) for j in range(i)]))
    limits = np.unique(sums[np.arange(1, n_chunks) * len(sums) // n_chunks])
    return np.append(limits, np.inf)
