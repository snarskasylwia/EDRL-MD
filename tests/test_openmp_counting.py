"""Tests of the OpenMP kernel (openmp_counting.pyx): pos, neg and coverage masks as count_covered and RuleSet.covers.

They need the compiled module (python setup.py build_ext --inplace).
"""

import numpy as np

import edrl_md.openmp_counting as kernel
from conftest import german_with_missing_values, make_rule
from edrl_md.evolution import EvolutionData, flatten_population, make_problem, split_rows, to_population
from edrl_md.rule_set import RuleSet, count_covered


def run_kernel(data, rule_sets, n_threads, n_blocks=7, chunk_size=3, masks=None):
    """Kernel for a list of rule sets – rules flattened as in the evolution (flatten_population).

    Returns a list of pairs [(pos, neg), ...], the coverage masks (rule set × example) and the chunk counters.
    """
    problem = make_problem(data, n_blocks, chunk_size)
    population = to_population(rule_sets, problem, max(len(rule_set.rules) for rule_set in rule_sets))
    arrays = flatten_population(population, problem)
    pos, neg, masks, counts = kernel.count_pos_neg(problem.X, problem.is_positive, arrays[0], arrays[1], arrays[2],
                                                   problem.value_offset, arrays[3], problem.block_first_chunk,
                                                   problem.chunk_start, n_threads, masks)
    return list(zip(pos.tolist(), neg.tolist())), masks, counts


def test_kernel_matches_count_covered_on_example(example):
    attributes = example["attributes"]
    a = make_rule(attributes, upper=1)                 # duration < 18
    b = make_rule(attributes, purpose=["radio/tv"])    # purpose = radio/tv
    c = make_rule(attributes, purpose=["education"])   # purpose = education
    rule_sets = [RuleSet([a, b], "good"), RuleSet([a, c], "good"), RuleSet([c], "good")]
    data = EvolutionData(example["X"], example["is_positive"], attributes, "good")
    expected = [count_covered(rule_set, data.X, data.is_positive) for rule_set in rule_sets]
    for n_threads in [1, 2]:
        assert run_kernel(data, rule_sets, n_threads)[0] == expected


def test_kernel_matches_rule_sets_with_missing_values():
    # Missing values satisfy the test (p. 63) – the kernel must count the same as count_covered and RuleSet.covers.
    data, rule_sets = german_with_missing_values(200)
    counts, masks, _ = run_kernel(data, rule_sets, 4)
    assert counts == [count_covered(rule_set, data.X, data.is_positive) for rule_set in rule_sets]
    for s, rule_set in enumerate(rule_sets):
        assert np.array_equal(masks[s].astype(bool), rule_set.covers(data.X))


def test_chunk_counts_match_coverage_for_any_number_of_threads():
    # pos and neg in each chunk = coverage of the examples of the chunk; the same with 1 and 4 threads.
    data, rule_sets = german_with_missing_values(50)
    problem = make_problem(data, 7, 3)
    _, masks, counts = run_kernel(data, rule_sets, 1)
    assert np.array_equal(run_kernel(data, rule_sets, 4)[2], counts)
    is_positive = problem.is_positive.astype(bool)
    for c in range(len(problem.chunk_start) - 1):
        rows = slice(problem.chunk_start[c], problem.chunk_start[c + 1])
        for s in range(len(rule_sets)):
            covered = masks[s, rows].astype(bool)
            assert counts[c, 2 * s] == np.sum(covered & is_positive[rows])
            assert counts[c, 2 * s + 1] == np.sum(covered & ~is_positive[rows])


def test_reused_masks_array_gives_the_same_result():
    # An array with leftovers from the previous generation must be overwritten completely.
    data, rule_sets = german_with_missing_values(50)
    expected = run_kernel(data, rule_sets, 1)
    for n_threads in [1, 4]:
        reused = np.ones((len(rule_sets), len(data.X)), dtype=np.uint8)
        counts, masks, chunk_counts = run_kernel(data, rule_sets, n_threads, masks=reused)
        assert masks is reused
        assert counts == expected[0]
        assert np.array_equal(masks, expected[1])
        assert np.array_equal(chunk_counts, expected[2])


def test_chunks_cover_blocks_without_gaps():
    # Example from split_rows: 10 rows, 2 blocks, chunks of 3 -> 0–2, 3–4 | 5–7, 8–9.
    block_first_chunk, chunk_start = split_rows(10, 2, 3)
    assert chunk_start.tolist() == [0, 3, 5, 8, 10]
    assert block_first_chunk.tolist() == [0, 2, 4]
