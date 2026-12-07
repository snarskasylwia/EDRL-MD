"""Testy zbioru reguł: pokrycie, ocena f (wzór 3.4), przycinanie τ."""

import pytest

from conftest import make_rule
from edrl_md.rule_set import RuleSet, count_covered, fitness, prune_rule_set


def rule_sets(example):
    """A: duration < 18 (klienci 0, 2), B: purpose = radio/tv (0, 1), C: purpose = education (2, 4)."""
    attributes = example["attributes"]
    a = make_rule(attributes, upper=1)
    b = make_rule(attributes, purpose=["radio/tv"])
    c = make_rule(attributes, purpose=["education"])
    return a, b, c


def test_count_covered(example):
    a, b, _ = rule_sets(example)
    positive, negative = count_covered(RuleSet([a, b], "good"), example["X"], example["is_positive"])
    assert (positive, negative) == (2, 1)


def test_fitness_with_bad_rule(example):
    a, b, _ = rule_sets(example)
    # Pr = (2 + 2 − 1) / 5 = 0.6, Compl = 1.5 / 2 + 1 = 1.75, f = 0.6 − 0.01 · 1.75
    score = fitness(RuleSet([a, b], "good"), example["X"], example["is_positive"], 0.01)
    assert score == pytest.approx(0.5825)


def test_fitness_with_good_rule(example):
    a, _, c = rule_sets(example)
    score = fitness(RuleSet([a, c], "good"), example["X"], example["is_positive"], 0.01)
    assert score == pytest.approx(0.9825)


def test_pruning_removes_rule_below_tau(example):
    attributes = example["attributes"]
    a = make_rule(attributes, upper=1)   # pokrywa 2 z 3 pozytywnych
    e = make_rule(attributes, lower=2)   # duration > 54: pokrywa 1 z 3 pozytywnych
    pruned = prune_rule_set(RuleSet([a, e], "good"), example["X"], example["is_positive"], tau=0.5)
    assert pruned.rules == [a]
