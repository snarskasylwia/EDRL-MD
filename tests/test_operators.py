"""Tests of the EDRL-MD operators (operators.py) on the population in arrays."""

import numpy as np

from conftest import german_with_missing_values, make_rule
from edrl_md.evolution import EvolutionData, evaluate, make_data_arrays, new_population, seed_random, to_population, \
    to_rule_set
from edrl_md.operators import covers_example, crossover, drop_string, insert_positive, mutate, mutation_step, \
    remove_negative, rule_around_example, widen_rule
from edrl_md.rule import Rule, create_rule_around_example
from edrl_md.rule_set import RuleSet, count_covered, rule_set_fingerprint


def example_population(example, rules_per_individual):
    """Population from the 5-client example: one individual per list of rules (at most 3 rules)."""
    data = EvolutionData(example["X"], example["is_positive"], example["attributes"], "good")
    data_arrays = make_data_arrays(data)
    rule_sets = [RuleSet(rules, "good") for rules in rules_per_individual]
    return data, data_arrays, to_population(rule_sets, data_arrays, 3)


def test_mutation_step_formula():
    # Δ(r, d) = ⌈d · (1 − r^0.3)⌉
    assert mutation_step(0.0, 10) == 10
    assert mutation_step(1.0, 10) == 0
    assert mutation_step(0.5, 2) == 1
    assert mutation_step(0.3, 0) == 0


def test_drop_string_needs_two_rules(example):
    attributes = example["attributes"]
    _, _, population = example_population(example, [[make_rule(attributes, upper=1)],
                                                     [make_rule(attributes, upper=1),
                                                      make_rule(attributes, purpose=["education"])]])
    seed_random(1)
    drop_string(population, 0)
    drop_string(population, 1)
    assert population.n_rules.tolist() == [1, 1]


def test_mutation_changes_each_segment_with_probability_p(example):
    # Alg. 3.1: each segment mutates independently with probability p_Mut. Individual: one rule without
    # tests, p_Mut = 0.1. Mutating a segment without a test creates a random test, which sometimes is
    # "no test": duration – threshold pair (0, 3) in 1 of 6 pairs, purpose – all 3 flags = 1 with chance 1/8.
    # So the individual changes with probability 1 − (1 − 0.1 · 5/6)(1 − 0.1 · 7/8) ≈ 0.1635:
    # expected 5000 · 0.1635 ≈ 818 changed, deviation ≈ 26 – interval 818 ± 5 deviations.
    _, data_arrays, _ = example_population(example, [])
    population = to_population([RuleSet([Rule(example["attributes"], "good")], "good")] * 5000, data_arrays, 1)
    before = (population.lower.copy(), population.upper.copy(), population.flags.copy())
    seed_random(1)
    for k in range(5000):
        mutate(population, data_arrays, k, 0.1)
    changed = ((population.lower != before[0]).any(axis=(1, 2)) | (population.upper != before[1]).any(axis=(1, 2))
               | (population.flags != before[2]).any(axis=(1, 2)))
    assert abs(changed.sum() - 818) < 131


def test_mutation_with_zero_probability_changes_nothing(example):
    data, data_arrays, population = example_population(example, [[make_rule(example["attributes"], lower=1, upper=2)]])
    mutate(population, data_arrays, 0, 0.0)
    rule = to_rule_set(population, data_arrays, 0, data.attributes, "good").rules[0]
    assert (rule.lower, rule.upper) == ([1, None], [2, None])


def test_crossover_keeps_number_of_rules(example):
    attributes = example["attributes"]
    _, data_arrays, population = example_population(example, [[make_rule(attributes, upper=1)],
                                                          [make_rule(attributes, purpose=["education"]),
                                                           make_rule(attributes, lower=2)]])
    seed_random(1)
    crossover(population, data_arrays, 0, 1)
    assert population.n_rules.tolist() == [1, 2]


def test_insert_positive_respects_max_rules(example):
    data, data_arrays, population = example_population(example, [[make_rule(example["attributes"], upper=1)]])
    before, _ = count_covered(to_rule_set(population, data_arrays, 0, data.attributes, "good"), data.X, data.is_positive)
    evaluate(population, data_arrays, alpha=0.01, n_threads=1)   # InsertPositive draws from the coverage of the evaluation
    seed_random(1)
    insert_positive(population, data_arrays, 0, 1)
    after, _ = count_covered(to_rule_set(population, data_arrays, 0, data.attributes, "good"), data.X, data.is_positive)
    assert population.n_rules[0] == 1
    assert after > before


def test_remove_negative_reduces_negatives(example):
    data, data_arrays, population = example_population(example, [[Rule(example["attributes"], "good")]])  # covers everybody
    evaluate(population, data_arrays, alpha=0.01, n_threads=1)
    seed_random(1)
    remove_negative(population, data_arrays, 0)
    _, negative = count_covered(to_rule_set(population, data_arrays, 0, data.attributes, "good"), data.X, data.is_positive)
    assert negative < 2


def test_rule_around_example_matches_rule_py(example):
    # The same rule as create_rule_around_example from rule.py – also with missing values (german).
    data_example, _, _ = example_population(example, [])
    for data in [data_example, german_with_missing_values(1)[0]]:
        data_arrays = make_data_arrays(data)
        population = new_population(data_arrays, 1, 1)
        for number in range(min(len(data.X), 200)):
            rule_around_example(population, data_arrays, 0, 0, data_arrays.X[number])
            population.n_rules[0] = 1
            expected = RuleSet([create_rule_around_example(data.X[number], data.attributes, "good")], "good")
            got = to_rule_set(population, data_arrays, 0, data.attributes, "good")
            assert rule_set_fingerprint(got) == rule_set_fingerprint(expected)


def test_covers_and_widen_match_rule_py():
    # covers_example as Rule.covers_example; after widening the rule covers the example and everything it covered.
    data, rule_sets = german_with_missing_values(100)
    data_arrays = make_data_arrays(data)
    population = to_population(rule_sets, data_arrays, 3)
    random_generator = np.random.RandomState(1)
    for k, rule_set in enumerate(rule_sets):
        example = data.X[random_generator.randint(len(data.X))]
        for r, rule in enumerate(rule_set.rules):
            assert covers_example(population, data_arrays, k, r, data_arrays.X[0]) == rule.covers_example(data.X[0])
            widen_rule(population, data_arrays, k, r, example)
            assert covers_example(population, data_arrays, k, r, example)
        widened = to_rule_set(population, data_arrays, k, data.attributes, "good")
        for before, after in zip(rule_set.rules, widened.rules):
            assert np.all(after.covers(data.X)[before.covers(data.X)])
