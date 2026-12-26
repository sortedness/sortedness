"""Weighted sums over all pairs of instances on a GPU."""

import numpy as np
import torch

from sortedness.evaluation.ordering import squared_distances

BYTES_PER_PAIR = 90  # memory of ``pairwise_sums`` for each pair of instances


def fits(n):
    """Whether there is a GPU with enough free memory for the pairs of ``n`` instances."""
    return torch.cuda.is_available() and n * (n - 1) // 2 * BYTES_PER_PAIR < torch.cuda.mem_get_info()[0]


def pairwise_sums(columns, rows, count, weight):
    """The same as ``sortedness.evaluation.weighted_tau.pairwise_sums``: all pairs are sorted for each instance."""
    first, second = torch.triu_indices(columns.shape[1], columns.shape[1], 1, device="cuda", dtype=torch.int32)
    count = torch.as_tensor(count, device="cuda").double()
    weight = torch.as_tensor(weight, device="cuda")
    weight_of_pair = torch.empty_like(weight)
    sums = []
    for row in rows:
        d = torch.as_tensor(squared_distances(columns, row), device="cuda")
        weight_of_pair[torch.argsort(d[first] + d[second], stable=True)] = weight
        sums.append((weight_of_pair @ count).item())
    return np.array(sums)
