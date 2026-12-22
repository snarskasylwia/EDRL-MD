"""Shared test data: 5 credit-g clients.

    client   duration   purpose     class
    0        6          radio/tv    good
    1        48         radio/tv    bad
    2        12         education   good
    3        24         new car     bad
    4        60         education   good
"""

import numpy as np
import pytest

from edrl_md.data import load_dataset
from edrl_md.evolution import EvolutionData, make_data_arrays, new_population, seed_random, to_rule_set
from edrl_md.operators import mutate, rule_around_example
from edrl_md.rule import Attribute, Rule, build_attributes

PURPOSE_VALUES = ["new car", "radio/tv", "education"]  # position on the list = number in X


@pytest.fixture
def example():
    """Example data: X, y, is_positive (class good) and column descriptions."""
    X = np.array([[6, 1], [48, 1], [12, 2], [24, 0], [60, 2]], dtype=float)
    y = np.array(["good", "bad", "good", "bad", "good"])
    duration = Attribute("duration", thresholds=[-np.inf, 18, 54, np.inf])
    purpose = Attribute("purpose", values=PURPOSE_VALUES)
    return {"X": X, "y": y, "is_positive": y == "good", "attributes": [duration, purpose]}


def make_rule(attributes, target_class="good", lower=None, upper=None, purpose=None):
    """Rule on the example: lower/upper – duration threshold numbers, purpose – allowed values.

    make_rule(attributes, upper=1) -> duration < 18; make_rule(attributes, purpose=["education"]) -> purpose = education
    """
    rule = Rule(attributes, target_class)
    if lower is not None:
        rule.lower[0] = lower
    if upper is not None:
        rule.upper[0] = upper
    if purpose is not None:
        rule.flags[1] = [value in purpose for value in PURPOSE_VALUES]
    return rule


def german_with_missing_values(n_sets):
    """german with missing values (NaN in 5% of cells) and n_sets random rule sets of 1–3 rules.

    Each rule: around a random example + strong mutation (p = 0.5 per segment).
    Returns (EvolutionData, list of RuleSet).
    """
    dataset = load_dataset("german")
    random_generator = np.random.RandomState(0)
    X = dataset.X.copy()
    X[random_generator.rand(*X.shape) < 0.05] = np.nan
    is_positive = dataset.y == "good"
    attributes = build_attributes(X, dataset.names, dataset.nominal_values, is_positive)
    data = EvolutionData(X, is_positive, attributes, "good")
    data_arrays = make_data_arrays(data)
    population = new_population(data_arrays, n_sets, 3)
    seed_random(0)
    for k in range(n_sets):
        population.n_rules[k] = random_generator.randint(1, 4)
        for r in range(population.n_rules[k]):
            rule_around_example(population, data_arrays, k, r, data_arrays.X[random_generator.randint(len(X))])
        mutate(population, data_arrays, k, 0.5)
    rule_sets = [to_rule_set(population, data_arrays, k, attributes, "good") for k in range(n_sets)]
    return data, rule_sets
