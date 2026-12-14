"""Tests of selection and evolution."""

import numpy as np
import pytest
from sklearn.utils import check_random_state

from conftest import make_rule
from deap import creator
from edrl_md.data import load_dataset
from edrl_md.evolution import EvolutionData, evolve_rule_set, linear_scaling, roulette_selection
from edrl_md.rule import build_attributes
from edrl_md.settings import EvolutionSettings


def test_linear_scaling_keeps_mean_and_gives_best_c_max_times_mean():
    scaled = linear_scaling([0.60, 0.65, 0.70, 0.72, 0.83], c_max=2.0)
    assert np.mean(scaled) == pytest.approx(0.70)
    assert max(scaled) == pytest.approx(1.40)


def test_linear_scaling_worst_goes_to_zero_instead_of_negative():
    scaled = linear_scaling([0.50, 0.80, 0.85, 0.85], c_max=2.0)
    assert scaled == pytest.approx([0.0, 0.9, 1.05, 1.05])


def test_linear_scaling_special_cases():
    assert linear_scaling([0.7, 0.7], c_max=2.0) == [0.7, 0.7]        # all equal
    assert linear_scaling([0.6, 0.8], c_max=1.0) == [0.7, 0.7]        # c_max = 1: equal chances


def test_roulette_returns_copies_and_is_repeatable(example):
    population = []
    for upper in [1, 2, 3, 1]:  # four individuals with different rules
        individual = creator.Individual([make_rule(example["attributes"], upper=upper)], "good")
        individual.fitness.values = (0.5,)
        population.append(individual)
    first = roulette_selection(population, [0.5, 0.5, 0.5, 1.5], check_random_state(1))
    second = roulette_selection(population, [0.5, 0.5, 0.5, 1.5], check_random_state(1))
    for copy in first:
        assert copy not in population  # "in" compares objects – a copy is a different object
    assert [ind.rules[0].upper for ind in first] == [ind.rules[0].upper for ind in second]


def test_same_seed_gives_same_evolution():
    dataset = load_dataset("heart-statlog")
    is_positive = dataset.y == "present"
    attributes = build_attributes(dataset.X, dataset.names, dataset.nominal_values, is_positive)
    data = EvolutionData(dataset.X, is_positive, attributes, "present")
    settings = EvolutionSettings(population_size=10, n_term=3)
    best_1, _ = evolve_rule_set(data, settings, check_random_state(1))
    best_2, _ = evolve_rule_set(data, settings, check_random_state(1))
    assert [rule.describe() for rule in best_1.rules] == [rule.describe() for rule in best_2.rules]
