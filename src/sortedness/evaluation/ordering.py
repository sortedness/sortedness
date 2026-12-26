"""Compiled functions on the order of values, shared by the measures."""

import numpy as np
from numba import njit, prange

LARGEST_BUCKET = 32  # elements; a bucket with more is sorted by comparisons
PARALLEL_SIZE = 2**17  # elements from which a sort or a count runs in parallel
PARALLEL_BITS = 6  # splits before the parallel ones
PIECES = 256  # pieces of a parallel sort
LOW_BITS = 2**32 - 1


@njit(cache=True)
def squared_distances(columns, i):
    """Squared distance from instance ``i`` to every instance; ``columns`` has one row per attribute."""
    n = columns.shape[1]
    squared = np.zeros(n)
    for start in range(0, n, 512):  # one instruction adds the attribute of several instances
        block = squared[start : start + 512]
        for c in range(len(columns)):
            own, others = columns[c, i], columns[c, start : start + 512]
            for j in range(len(block)):
                block[j] += (others[j] - own) ** 2
    return squared


@njit(cache=True)
def run_end(values, order, start, end):
    """End of the run of equal values that begins at ``start`` in the sorted ``order``."""
    position = start + 1
    while position < end and values[order[position]] == values[order[start]]:
        position += 1
    return position


@njit(cache=True)
def order_rank(order):
    """Position of each element in ``order``."""
    rank = np.empty(len(order), dtype=np.int64)
    for position in range(len(order)):
        rank[order[position]] = position
    return rank


@njit(cache=True)
def order_by(values, index, parallel):
    """Order of the elements by value, and by index between equal values."""
    n = len(values)
    if not parallel or n < PARALLEL_SIZE:
        order = np.arange(n)
        return sort_together(values.copy(), index.copy(), order)
    sample = np.sort(values[:: max(1, n // (32 * PIECES))])
    limits = np.unique(sample[:: max(1, len(sample) // PIECES)])
    return _order_by_pieces(values, index, limits)


@njit(parallel=True, cache=True)
def _order_by_pieces(values, index, limits):
    """The same as ``order_by``: the elements between two consecutive limits are sorted in parallel."""
    n, n_pieces = len(values), len(limits) + 1
    n_parts = 64
    piece = np.empty(n, dtype=np.int32)
    size = np.zeros((n_pieces, n_parts), dtype=np.int64)
    edges = np.linspace(0, n, n_parts + 1).astype(np.int64)
    for part in prange(n_parts):
        own = np.zeros(n_pieces, dtype=np.int64)
        for i in range(edges[part], edges[part + 1]):
            piece[i] = np.searchsorted(limits, values[i], side="right")
            own[piece[i]] += 1
        size[:, part] = own
    ends = np.cumsum(size.ravel())
    free = (ends - size.ravel()).reshape(n_pieces, n_parts)
    order = np.empty(n, dtype=np.int64)
    for part in prange(n_parts):
        own = free[:, part].copy()
        for i in range(edges[part], edges[part + 1]):
            order[own[piece[i]]] = i
            own[piece[i]] += 1
    for p in prange(n_pieces):
        elements = order[free[p, 0] : ends[(p + 1) * n_parts - 1]].copy()
        order[free[p, 0] : free[p, 0] + len(elements)] = sort_together(values[elements], index[elements], elements)
    return order


@njit(cache=True)
def sort_together(values, index, items):
    """The ``items`` in increasing order of their value, and of their index between equal values.

    One bucket per element on average, then an insertion sort, which only moves elements within a bucket.
    """
    n = len(values)
    if n == 0:
        return items
    low, high = values.min(), values.max()
    scale = (n - 1) / (high - low) if high > low else 0.0
    bucket = np.empty(n, dtype=np.int32)
    free = np.zeros(n + 1, dtype=np.int32)
    for i in range(n):
        bucket[i] = int((values[i] - low) * scale)
        free[bucket[i] + 1] += 1
    if free.max() > LARGEST_BUCKET:
        order = np.argsort(index, kind="mergesort")
        return items[order[np.argsort(values[order], kind="mergesort")]]
    for b in range(n):
        free[b + 1] += free[b]
    value_at, index_at, item_at = np.empty_like(values), np.empty_like(index), np.empty_like(items)
    for i in range(n):
        slot = free[bucket[i]]
        free[bucket[i]] = slot + 1
        value_at[slot], index_at[slot], item_at[slot] = values[i], index[i], items[i]
    for position in range(1, n):
        value, own, item = value_at[position], index_at[position], item_at[position]
        slot = position
        while slot > 0 and (value_at[slot - 1] > value or (value_at[slot - 1] == value and index_at[slot - 1] > own)):
            value_at[slot], index_at[slot], item_at[slot] = value_at[slot - 1], index_at[slot - 1], item_at[slot - 1]
            slot -= 1
        value_at[slot], index_at[slot], item_at[slot] = value, own, item
    return item_at


@njit(cache=True)
def smaller_before(permutation, parallel):
    """Number of smaller elements before each element of a permutation of 0, ..., n - 1.

    The elements are split by their highest bit, in order: each one in the upper half has all those already in the lower
    half before it. Both halves are then split by the next bit, and so on. The high bits of a word hold the count.
    """
    n = len(permutation)
    words, buffer = permutation.copy(), np.empty(n, dtype=np.int64)
    bit = max(0, int(np.ceil(np.log2(max(n, 2)))) - 1)
    if parallel and n >= PARALLEL_SIZE:
        for _ in range(PARALLEL_BITS):
            _split(words, buffer, 0, n, bit)
            words, buffer = buffer, words
            bit -= 1
        words = _split_in_parallel(words, buffer, bit)
    else:
        words = _split_fully(words, buffer, 0, n, bit)
    count = np.empty(n, dtype=np.int64)
    rank = np.empty(n, dtype=np.int64)
    for word in words:
        rank[word & LOW_BITS] = word >> 32
    for position in range(n):
        count[position] = rank[permutation[position]]
    return count


@njit(parallel=True, cache=True)
def _split_in_parallel(words, buffer, bit):
    n, size = len(words), 2 << bit
    result = np.empty(n, dtype=np.int64)
    for node in prange((n + size - 1) // size):
        start, end = node * size, min(n, (node + 1) * size)
        result[start:end] = _split_fully(words, buffer, start, end, bit)[start:end]
    return result


@njit(cache=True)
def _split_fully(words, buffer, start, end, bit):
    while bit >= 0:
        _split(words, buffer, start, end, bit)
        words, buffer = buffer, words
        bit -= 1
    return words


@njit(cache=True)
def _split(words, buffer, start, end, bit):
    """Split each group of elements that have equal bits above ``bit``; it occupies the positions of its values."""
    half = 1 << bit
    for first in range(start, end, 2 * half):
        lower, upper = first, first + half
        for position in range(first, min(end, first + 2 * half)):
            word = words[position]
            if word & half:
                buffer[upper] = word + ((lower - first) << 32)
                upper += 1
            else:
                buffer[lower] = word
                lower += 1
