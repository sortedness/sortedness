# Changelog

## 4.261225.0

Changed
- `sortedness`, `rsortedness` and `pwsortedness` are compiled by Numba and much faster, with the same values.
  The first two do not store the distances between all instances anymore, and the last one can use a GPU.
- The measures are imported from `sortedness`; the modules `sortedness.local`, `sortedness.global_` and
  `sortedness.misc` do not exist anymore.
- `i` accepts a list of instances, for estimates on large data.
- `n_jobs` replaces the parameters of parallel processing; only correlation functions other than `weightedtau` use it.
  There are no Cython extensions to compile.
- `pwsortedness` accepts only the `weigher` of `weightedtau`, as a function of an array of ranks.
- `stress` is always metric.
- `weightedtau` is the default correlation function, as in the releases up to 2.231107.1.
- Poetry is used for packaging, tests and releases.

Removed
- Experimental techniques, measures, experiments and data that do not belong to the workshop paper.
