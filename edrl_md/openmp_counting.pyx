# cython: language_level=3, boundscheck=False, wraparound=False
"""OpenMP kernel: coverage of the examples by the rule sets, computed on several threads at once.

count_pos_neg – for each rule set: how many positive (pos) and negative (neg) examples it covers,
                how many in each chunk of data, and WHICH examples it covers (mask) – evaluation of the
                individuals and drawing of e+ / e− in ONE round per generation (dissertation 5.5.1–5.5.3).
Coverage of one example is checked by the helper rule_set_covers_row.

Cython turns this file into C (openmp_counting.c), and the C compiler makes a module that Python imports:
    import edrl_md.openmp_counting as kernel
Build once, and after every change of this file (see setup.py):
    python setup.py build_ext --inplace

PARALLEL PART (dissertation, Fig. 5.7b – split of the examples):
The examples are split into n_blocks equal blocks – in the evolution as many as threads, like the data
parts of the slave processors (5.5.1, step 0) – and the loop over blocks (prange) is shared by the threads.
Each block is cut into chunks of at most CHUNK_SIZE rows (evolution.py, make_problem). For each chunk
pos/neg of all rule sets go to its own row of counters (the rows are summed at the end – a reduction),
and the coverage of its examples goes to the masks (each example has its own position, so the threads do
not get in each other's way) – one parallel loop per generation. The chunk counters are used to draw
e+ / e− (evolution.py, draw_example). The result is the same as without threads.

Coverage as in Rule.compute_covers (rule.py):
  - numeric column: lower < value < upper,
  - nominal column: the flag of the value = 1 (allowed),
  - a missing value (NaN) always satisfies the test (p. 78),
  - a rule set covers an example if ANY of its rules covers it.

Cython settings in the first line: Python 3 syntax, no bounds checking (the arrays are prepared by
evolution.py and checked by the tests), no negative indices.
"""

from cython.parallel import prange
# isnan from the C math library – works without Python, so it can be used in the threads.
from libc.math cimport isnan
from libc.string cimport memset

import numpy as np


cdef inline bint rule_set_covers_row(const double[:, ::1] X, Py_ssize_t i,
                                     const double[:, ::1] lower, const double[:, ::1] upper,
                                     const unsigned char[:, ::1] allowed, const int[::1] value_offset,
                                     Py_ssize_t first_rule, Py_ssize_t end_rule) noexcept nogil:
    """True if example i is covered by ANY of the rules first_rule … end_rule − 1.

    A C function (cdef, inline) without exceptions and without the GIL, so it can be called inside prange.
    """
    cdef Py_ssize_t r, j
    cdef bint passes
    cdef double value
    cdef Py_ssize_t n_columns = X.shape[1]

    for r in range(first_rule, end_rule):
        # does rule r satisfy ALL tests
        passes = True
        for j in range(n_columns):
            value = X[i, j]
            if isnan(value):
                continue  # a missing value always satisfies the test (p. 78)
            if value_offset[j] >= 0:
                # nominal column: the value is the category number
                if allowed[r, value_offset[j] + <Py_ssize_t>value] == 0:
                    passes = False
                    break
            elif not (lower[r, j] < value < upper[r, j]):
                # numeric column: value outside the interval (lower, upper)
                passes = False
                break
        if passes:
            return True  # one covering rule is enough (disjunction of the rules)
    return False


def count_pos_neg(const double[:, ::1] X, const unsigned char[::1] is_positive,
                  const double[:, ::1] lower, const double[:, ::1] upper,
                  const unsigned char[:, ::1] allowed, const int[::1] value_offset,
                  const int[::1] set_start, const int[::1] block_first_chunk, const int[::1] chunk_start,
                  int n_threads, masks=None):
    """pos, neg (in total and in each chunk) and the coverage mask of each rule set – ONE parallel loop
    per generation.

    As in the dissertation (5.5.1–5.5.3): one round per generation – all rule sets are evaluated together,
    and the same pass over the data produces the coverage masks from which InsertPositive and
    RemoveNegative draw their examples (5.5.2).

    X – data (row = example); is_positive – 1 positive, 0 negative;
    lower, upper, allowed, value_offset, set_start – rule sets from flatten_population (evolution.py);
    block_first_chunk, chunk_start – blocks (one block = the work of one thread) and chunks (make_problem);
    n_threads – number of threads;
    masks – uint8 array (rule set × example) reused between calls (its content is overwritten);
            None = a new array in each call.
    Returns (pos, neg, masks, counts): pos and neg – one number per rule set; masks[s, i] = 1 if rule set s
    covers example i; counts[c, 2·s] and counts[c, 2·s + 1] – pos and neg of rule set s in chunk c.
    """
    cdef Py_ssize_t n_rows = X.shape[0]
    cdef Py_ssize_t n_sets = set_start.shape[0] - 1
    cdef Py_ssize_t n_blocks = block_first_chunk.shape[0] - 1
    cdef Py_ssize_t n_chunks = chunk_start.shape[0] - 1
    cdef Py_ssize_t i, s, b, c

    # A separate row of counters for each chunk: a chunk belongs to one block and a block to one thread,
    # so the threads write to different rows (a manual reduction: the rows are summed at the end).
    # The row width is rounded up to a multiple of 16 ints (64 bytes = one cache line), so the rows of
    # different threads never share a cache line (no false sharing).
    cdef Py_ssize_t row_width = ((2 * n_sets + 15) // 16) * 16
    counts = np.zeros((n_chunks, max(row_width, 16)), dtype=np.intc)
    cdef int[:, ::1] counts_view = counts

    # Coverage masks: row s = rule set s, column i = example i; each thread writes only the columns of
    # its own examples. An array passed in (evolve_rule_set – one per evolution) saves memory allocation
    # in every generation; the threads clear it, each its own chunks (memset below).
    cdef bint clear_masks = masks is not None
    if masks is None:
        masks = np.zeros((n_sets, n_rows), dtype=np.uint8)
    elif masks.shape != (n_sets, n_rows):
        raise ValueError(f"masks has shape {masks.shape}, needed {(n_sets, n_rows)}")
    cdef unsigned char[:, ::1] masks_view = masks

    # One parallel loop over the blocks (#pragma omp parallel for), inside: the chunks of the block,
    # their examples and all rule sets. Each row of X is read once and checked for all rule sets.
    for b in prange(n_blocks, nogil=True, num_threads=n_threads, schedule="static"):
        for c in range(block_first_chunk[b], block_first_chunk[b + 1]):
            if clear_masks:
                for s in range(n_sets):
                    memset(&masks_view[s, chunk_start[c]], 0, chunk_start[c + 1] - chunk_start[c])
            for i in range(chunk_start[c], chunk_start[c + 1]):
                for s in range(n_sets):
                    # the rules of rule set s are rows set_start[s] … set_start[s + 1] − 1
                    if rule_set_covers_row(X, i, lower, upper, allowed, value_offset, set_start[s], set_start[s + 1]):
                        masks_view[s, i] = 1
                        if is_positive[i]:
                            counts_view[c, 2 * s] += 1
                        else:
                            counts_view[c, 2 * s + 1] += 1

    # Sum of the chunk rows (after the parallel loop, without threads).
    pos_counts = counts[:, 0:2 * n_sets:2].sum(axis=0).astype(np.intc)
    neg_counts = counts[:, 1:2 * n_sets:2].sum(axis=0).astype(np.intc)
    return pos_counts, neg_counts, masks, counts
