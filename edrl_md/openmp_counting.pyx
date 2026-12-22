# cython: language_level=3, boundscheck=False, wraparound=False
"""OpenMP kernel: coverage of the examples by the rule sets, computed on several threads at once.

count_pos_neg – for each rule set: how many positive (pos) and negative (neg) examples it covers,
                how many in each chunk of data, and WHICH examples it covers (mask) – evaluation of the
                individuals and drawing of e+ / e− in ONE round per generation (dissertation 5.5.1–5.5.3).
One block of data (the work of one thread) is computed by the helper count_block.

Cython turns this file into C (openmp_counting.c), and the C compiler makes a module that Python imports:
    import edrl_md.openmp_counting as kernel
Build once, and after every change of this file (see setup.py):
    python setup.py build_ext --inplace

PARALLEL PART (dissertation, Fig. 5.7b – split of the examples):
The examples are split into n_blocks equal blocks – in the evolution as many as threads, like the data
parts of the slave processors (5.5.1, step 0) – and the loop over blocks (prange) is shared by the threads.
Each block is cut into chunks of at most CHUNK_SIZE rows (evolution.py, make_data_arrays). For each chunk
pos/neg of all rule sets go to its own row of counters (the rows are summed at the end – a reduction),
and the coverage of its examples goes to the masks (each example has its own position, so the threads do
not get in each other's way) – one parallel loop per generation. The chunk counters are used to draw
e+ / e− (evolution.py, draw_example). The result is the same as without threads.

Coverage as in Rule.compute_covers (rule.py):
  - numeric column: lower < value < upper,
  - nominal column: the flag of the value = 1 (allowed),
  - a missing value always satisfies the test (p. 78),
  - a rule set covers an example if ANY of its rules covers it.

SPEED (the result does not change):
  - only the columns on which a rule has a test are checked (test list from flatten_population),
  - the kernel works COLUMN-WISE: one test for all rows of a chunk, then the next one. Such a simple loop
    without "if" lets the processor compare dozens of rows with one instruction (SIMD),
  - instead of floats (8 bytes) it compares value CODES – positions relative to the thresholds (2 bytes,
    make_codes in evolution.py). The thresholds of an individual are numbers anyway, so
    "threshold a < value < threshold b" is exactly "2a < code < 2b".

Cython settings in the first line: Python 3 syntax, no bounds checking (the arrays are prepared by
evolution.py and checked by the tests), no negative indices.
"""

from cython.parallel import prange
# memset from the C library – works without Python, so it can be used in the threads.
from libc.stdint cimport uint16_t, uint32_t
from libc.string cimport memset

import numpy as np


# Type of the value codes: 2 bytes, or 4 bytes when a column has more than about 32 thousand thresholds.
# Cython builds both versions of the functions and picks one by the type of the codes array.
ctypedef fused code_t:
    uint16_t
    uint32_t


cdef unsigned char apply_test(const code_t* codes, Py_ssize_t n, code_t low, code_t high,
                     unsigned char* passes) noexcept nogil:
    """passes[i] &= (low < codes[i] < high or missing value) – numeric test for n rows at once.

    Returns 0 when no row satisfies the tests any more (the remaining tests of the rule can be skipped)."""
    cdef unsigned char any_left = 0
    cdef code_t missing = <code_t>(-1)   # the largest number of the type = missing value (make_codes)
    cdef Py_ssize_t i
    for i in range(n):
        passes[i] &= ((codes[i] > low) & (codes[i] < high)) | (codes[i] == missing)
        any_left |= passes[i]
    return any_left


cdef unsigned char apply_nominal_test(const code_t* codes, Py_ssize_t n, const unsigned char* allowed,
                             unsigned char* passes) noexcept nogil:
    """passes[i] &= (value allowed or missing value) – nominal test; allowed[v] = flag of value v.

    Returns 0 when no row satisfies the tests any more."""
    cdef unsigned char any_left = 0
    cdef code_t missing = <code_t>(-1)
    cdef Py_ssize_t i
    for i in range(n):
        if codes[i] != missing:
            passes[i] &= allowed[codes[i]]
        any_left |= passes[i]
    return any_left


cdef void count_block(const code_t[:, ::1] codes, const unsigned char[::1] is_positive,
                      const int[::1] set_start, const int[::1] test_start, const int[:, ::1] tests,
                      const unsigned char[:, ::1] allowed, const int[::1] value_offset,
                      Py_ssize_t first_chunk, Py_ssize_t end_chunk, const int[::1] chunk_start,
                      unsigned char* passes, unsigned char[:, ::1] masks, int[:, ::1] counts) noexcept nogil:
    """Masks and counters of chunks first_chunk … end_chunk − 1 (one block = the work of one thread).

    passes – helper array of this thread: which rows of the chunk satisfy the tests of the current rule;
    the mask of a rule set is the OR of the passes of its rules.
    """
    cdef Py_ssize_t c, s, r, t, i, start, n, column
    cdef unsigned char* mask
    cdef const unsigned char* positive
    cdef int covered, covered_positive
    cdef unsigned char any_left
    for c in range(first_chunk, end_chunk):
        start = chunk_start[c]
        n = chunk_start[c + 1] - start
        positive = &is_positive[start]
        for s in range(set_start.shape[0] - 1):
            mask = &masks[s, start]
            memset(mask, 0, n)
            for r in range(set_start[s], set_start[s + 1]):
                memset(passes, 1, n)
                any_left = 1
                for t in range(test_start[r], test_start[r + 1]):
                    column = tests[t, 0]
                    if value_offset[column] >= 0:
                        any_left = apply_nominal_test(&codes[column, start], n, &allowed[r, value_offset[column]], passes)
                    else:
                        any_left = apply_test(&codes[column, start], n, <code_t>tests[t, 1], <code_t>tests[t, 2], passes)
                    if not any_left:
                        break   # the rule covers nobody in this chunk
                if any_left:
                    for i in range(n):
                        mask[i] |= passes[i]
            covered = 0
            covered_positive = 0
            for i in range(n):
                covered += mask[i]
                covered_positive += mask[i] & positive[i]
            counts[c, 2 * s] = covered_positive
            counts[c, 2 * s + 1] = covered - covered_positive


def count_pos_neg(const code_t[:, ::1] codes, const unsigned char[::1] is_positive,
                  const int[::1] value_offset, const int[::1] set_start, const int[::1] test_start,
                  const int[:, ::1] tests, const unsigned char[:, ::1] allowed,
                  const int[::1] block_first_chunk, const int[::1] chunk_start, int n_threads, masks=None):
    """pos, neg (in total and in each chunk) and the coverage mask of each rule set – ONE parallel loop
    per generation.

    As in the dissertation (5.5.1–5.5.3): one round per generation – all rule sets are evaluated together,
    and the same pass over the data produces the coverage masks from which InsertPositive and
    RemoveNegative draw their examples (5.5.2).

    codes – data as codes, row = COLUMN of the table, column = example (make_codes in evolution.py);
    is_positive – 1 positive, 0 negative; value_offset – start of the flags of a nominal column (−1: numeric);
    set_start, test_start, tests, allowed – rule sets from flatten_population (evolution.py);
    block_first_chunk, chunk_start – blocks (one block = the work of one thread) and chunks (make_data_arrays);
    n_threads – number of threads;
    masks – uint8 array (rule set × example) reused between calls (its content is overwritten);
            None = a new array in each call.
    Returns (pos, neg, masks, counts): pos and neg – one number per rule set; masks[s, i] = 1 if rule set s
    covers example i; counts[c, 2·s] and counts[c, 2·s + 1] – pos and neg of rule set s in chunk c.
    """
    cdef Py_ssize_t n_rows = codes.shape[1]
    cdef Py_ssize_t n_sets = set_start.shape[0] - 1
    cdef Py_ssize_t n_blocks = block_first_chunk.shape[0] - 1
    cdef Py_ssize_t n_chunks = chunk_start.shape[0] - 1
    cdef Py_ssize_t b

    # A separate row of counters for each chunk: a chunk belongs to one block and a block to one thread,
    # so the threads write to different rows (a manual reduction: the rows are summed at the end).
    # The row width is rounded up to a multiple of 16 ints (64 bytes = one cache line), so the rows of
    # different threads never share a cache line (no false sharing).
    cdef Py_ssize_t row_width = ((2 * n_sets + 15) // 16) * 16
    counts = np.zeros((n_chunks, max(row_width, 16)), dtype=np.intc)
    cdef int[:, ::1] counts_view = counts

    # Coverage masks: row s = rule set s, column i = example i; each thread writes only the columns of
    # its own examples. An array passed in (evolve_rule_set – one per evolution) saves memory allocation
    # in every generation; it needs no clearing, because count_block writes every position.
    if masks is None:
        masks = np.empty((n_sets, n_rows), dtype=np.uint8)
    elif masks.shape != (n_sets, n_rows):
        raise ValueError(f"masks has shape {masks.shape}, needed {(n_sets, n_rows)}")
    cdef unsigned char[:, ::1] masks_view = masks

    # Helper array passes for each block, 64 bytes apart – no false sharing.
    cdef Py_ssize_t longest = np.diff(chunk_start).max()
    cdef unsigned char[:, ::1] passes = np.empty((n_blocks, longest + 64), dtype=np.uint8)

    # One parallel loop over the blocks (#pragma omp parallel for); in the evolution one block per thread.
    for b in prange(n_blocks, nogil=True, num_threads=n_threads, schedule="static"):
        count_block(codes, is_positive, set_start, test_start, tests, allowed, value_offset,
                    block_first_chunk[b], block_first_chunk[b + 1], chunk_start, &passes[b, 0], masks_view, counts_view)

    # Sum of the chunk rows (after the parallel loop, without threads).
    pos_counts = counts[:, 0:2 * n_sets:2].sum(axis=0).astype(np.intc)
    neg_counts = counts[:, 1:2 * n_sets:2].sum(axis=0).astype(np.intc)
    return pos_counts, neg_counts, masks, counts
