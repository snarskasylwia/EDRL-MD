"""Tests of the EDRL-MD evolution (evolution.py): population in arrays, selection, evaluation, whole evolution."""

import numpy as np
import pytest

from conftest import german_with_missing_values, make_rule
from edrl_md.data import load_dataset
import edrl_md.openmp_counting as kernel
from edrl_md.evolution import EvolutionData, create_initial_population, draw_example, evaluate, \
    evolve_rule_set, flatten_population, linear_scaling, make_problem, new_population, recombine, seed_random, \
    select, to_population, to_rule_set
from edrl_md.rule import build_attributes
from edrl_md.rule_set import RuleSet, count_covered, rule_set_fingerprint
from edrl_md.settings import EvolutionSettings


def heart_data():
    dataset = load_dataset("heart-statlog")
    is_positive = dataset.y == "present"
    attributes = build_attributes(dataset.X, dataset.names, dataset.nominal_values, is_positive)
    return EvolutionData(dataset.X, is_positive, attributes, "present")


def check_drawn_examples(population, problem, k, covered):
    """e+ of individual k is an uncovered positive, e− a covered negative (−1 only if there is none)."""
    is_positive = problem.is_positive.astype(bool)
    uncovered_positive = np.flatnonzero(is_positive & ~covered)
    covered_negative = np.flatnonzero(~is_positive & covered)
    assert population.e_plus[k] in uncovered_positive if len(uncovered_positive) else population.e_plus[k] == -1
    assert population.e_minus[k] in covered_negative if len(covered_negative) else population.e_minus[k] == -1


def test_linear_scaling_keeps_mean_and_gives_best_c_max_times_mean():
    scaled = linear_scaling(np.array([0.60, 0.65, 0.70, 0.72, 0.83]), 2.0)
    assert np.mean(scaled) == pytest.approx(0.70)
    assert max(scaled) == pytest.approx(1.40)


def test_linear_scaling_worst_goes_to_zero_instead_of_negative():
    scaled = linear_scaling(np.array([0.50, 0.80, 0.85, 0.85]), 2.0)
    assert scaled.tolist() == pytest.approx([0.0, 0.9, 1.05, 1.05])


def test_linear_scaling_special_cases():
    assert linear_scaling(np.array([0.7, 0.7]), 2.0).tolist() == [0.7, 0.7]   # all equal
    assert linear_scaling(np.array([0.6, 0.8]), 1.0).tolist() == pytest.approx([0.7, 0.7])  # c_max = 1


def test_selection_copies_individuals_and_is_repeatable(example):
    data = EvolutionData(example["X"], example["is_positive"], example["attributes"], "good")
    problem = make_problem(data)
    source = to_population([RuleSet([make_rule(example["attributes"], upper=upper)], "good")
                            for upper in [1, 2, 3, 1]], problem, 1)
    source.scores[:] = [0.5, 0.5, 0.5, 1.5]
    chosen = []
    for _ in range(2):
        target = new_population(problem, 4, 1)
        seed_random(1)
        select(source, target, 2.0)
        chosen.append(target.upper[:, 0, 0].tolist())
        assert set(target.scores.tolist()) <= {0.5, 1.5}   # each selected one is a copy of a source individual
    assert chosen[0] == chosen[1]


def test_problem_description(example):
    problem = make_problem(EvolutionData(example["X"], example["is_positive"], example["attributes"], "good"))
    assert problem.is_numeric.tolist() == [True, False]
    assert problem.n_thresholds.tolist() == [4, 0]
    assert problem.n_values.tolist() == [0, 3]
    assert problem.value_offset.tolist() == [-1, 0]
    assert problem.positive_numbers.tolist() == [0, 2, 4]


def test_tables_and_objects_round_trip():
    data, rule_sets = german_with_missing_values(100)
    problem = make_problem(data)
    population = to_population(rule_sets, problem, 3)
    for k, rule_set in enumerate(rule_sets):
        assert rule_set_fingerprint(to_rule_set(population, problem, k, data.attributes, "good")) == \
            rule_set_fingerprint(rule_set)


def test_evaluation_matches_rule_set():
    # Fitness f = Pr − α·Compl (Eqs. 3.1, 3.3, 3.4) as from count_covered and RuleSet.complexity_weight.
    data, rule_sets = german_with_missing_values(100)
    problem = make_problem(data)
    population = to_population(rule_sets, problem, 3)
    evaluate(population, problem, alpha=0.01, n_threads=2)
    n_negative = len(problem.negative_numbers)
    for k, rule_set in enumerate(rule_sets):
        pos, neg = count_covered(rule_set, data.X, data.is_positive)
        accuracy = (pos + n_negative - neg) / len(data.X)
        expected = accuracy - 0.01 * (rule_set.complexity_weight() / len(data.attributes) + 1)
        assert np.isclose(population.scores[k], expected, rtol=0, atol=1e-12)
        check_drawn_examples(population, problem, k, rule_set.covers(data.X))


def test_drawn_examples_stay_correct_after_operators(example):
    # After the operators (with random draws) and evaluation: e+ and e− of each individual match the coverage of its rules.
    for data in [EvolutionData(example["X"], example["is_positive"], example["attributes"], "good"),
                 german_with_missing_values(1)[0]]:
        problem = make_problem(data)
        population = new_population(problem, 20, 3)
        seed_random(3)
        create_initial_population(population, problem)
        evaluate(population, problem, 0.01, 1)
        for _ in range(30):
            recombine(population, problem, 0.7, 0.05, 0.3, 0.5, 3)
            evaluate(population, problem, 0.01, 1)
            for k in range(20):
                rule_set = to_rule_set(population, problem, k, data.attributes, "good")
                assert 1 <= population.n_rules[k] <= 3
                check_drawn_examples(population, problem, k, rule_set.covers(data.X))


def test_same_seed_gives_same_evolution():
    data = heart_data()
    settings = EvolutionSettings(population_size=10, n_term=3)
    best_1, _ = evolve_rule_set(data, settings, 1)
    best_2, _ = evolve_rule_set(data, settings, 1)
    assert [rule.describe() for rule in best_1.rules] == [rule.describe() for rule in best_2.rules]


def test_same_rules_and_scores_for_any_number_of_threads():
    data = heart_data()
    best_1, logbook_1 = evolve_rule_set(data, EvolutionSettings(n_term=20, n_threads=1), 1)
    best_2, logbook_2 = evolve_rule_set(data, EvolutionSettings(n_term=20, n_threads=2), 1)
    assert [rule.describe() for rule in best_1.rules] == [rule.describe() for rule in best_2.rules]
    # Fitness in every generation – bit for bit (==), not approximately.
    assert logbook_1.select("best") == logbook_2.select("best")
    assert logbook_1.select("average") == logbook_2.select("average")


def test_each_candidate_has_equal_chance():
    # Operator definition (3.4.3–3.4.4): each uncovered positive / covered negative with the same chance,
    # although a block is drawn first and then an example in the block. 100 draws per candidate: mean 100,
    # deviation about 10 – each candidate must come 40–170 times (6 deviations), nobody outside the candidates.
    data, rule_sets = german_with_missing_values(5)
    problem = make_problem(data, n_blocks=7, chunk_size=3)
    population = to_population(rule_sets, problem, 3)
    arrays = flatten_population(population, problem)
    pos, neg, masks, counts = kernel.count_pos_neg(problem.X, problem.is_positive, arrays[0], arrays[1], arrays[2],
                                                   problem.value_offset, arrays[3], problem.block_first_chunk,
                                                   problem.chunk_start, 2)
    seed_random(7)
    is_positive = problem.is_positive.astype(bool)
    for s in range(len(rule_sets)):
        covered = masks[s].astype(bool)
        for want_positive, want_covered, column, n in [(True, False, 2 * s, is_positive.sum() - pos[s]),
                                                       (False, True, 2 * s + 1, neg[s])]:
            candidates = np.flatnonzero((is_positive == want_positive) & (covered == want_covered))
            assert len(candidates) == n
            if n == 0 or n > 300:
                continue
            draws = [draw_example(problem, masks, counts, s, column, n, want_positive, want_covered)
                     for _ in range(100 * n)]
            values, how_often = np.unique(draws, return_counts=True)
            assert values.tolist() == candidates.tolist()
            assert how_often.min() > 40 and how_often.max() < 170


def test_drawn_examples_do_not_depend_on_blocks_and_chunks():
    # The number t points to the t-th candidate in row order – the split into blocks (= number of threads)
    # and chunks changes nothing.
    data, rule_sets = german_with_missing_values(50)
    drawn = []
    for n_blocks, chunk_size in [(1, 1024), (5, 7), (64, 3)]:
        problem = make_problem(data, n_blocks, chunk_size)
        population = to_population(rule_sets, problem, 3)
        seed_random(11)
        evaluate(population, problem, 0.01, 2)
        drawn.append((population.e_plus.tolist(), population.e_minus.tolist()))
    assert drawn[0] == drawn[1] == drawn[2]
