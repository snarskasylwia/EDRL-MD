"""Testy reguły: progi graniczne, pokrycie, kopia, waga złożoności."""

import numpy as np

from conftest import make_rule
from edrl_md.rule import Rule, compute_boundary_thresholds, create_rule_around_example


def test_boundary_thresholds_lie_between_class_changes(example):
    # duration posortowane: 6 (good), 12 (good), 24 (bad), 48 (bad), 60 (good)
    thresholds = compute_boundary_thresholds(example["X"][:, 0], example["is_positive"])
    assert thresholds == [-np.inf, 18, 54, np.inf]


def test_rule_without_tests_covers_everyone(example):
    rule = Rule(example["attributes"], "good")
    assert rule.covers(example["X"]).tolist() == [True] * 5


def test_interval_and_nominal_value(example):
    # 18 < duration < 54 ∧ purpose = radio/tv -> tylko klient 1
    rule = make_rule(example["attributes"], lower=1, upper=2, purpose=["radio/tv"])
    assert rule.covers(example["X"]).tolist() == [False, True, False, False, False]


def test_missing_value_does_not_block_coverage(example):
    X = example["X"].copy()
    X[0, 0] = np.nan  # klient 0 bez wartości duration
    rule = make_rule(example["attributes"], lower=1, upper=2)  # 18 < duration < 54
    assert rule.covers(X)[0]


def test_copy_is_independent(example):
    rule = make_rule(example["attributes"], upper=1)
    copy = rule.copy()
    copy.upper[0] = 2
    assert rule.upper[0] == 1


def test_complexity_weight(example):
    attributes = example["attributes"]
    assert make_rule(attributes, upper=1).complexity_weight() == 0.5            # jednostronny
    assert make_rule(attributes, lower=1, upper=2).complexity_weight() == 1     # przedział
    assert make_rule(attributes, purpose=["education"]).complexity_weight() == 1  # nominalny


def test_rule_around_example_covers_it(example):
    rule = create_rule_around_example(example["X"][0], example["attributes"], "good")
    assert rule.covers(example["X"])[0]
    assert rule.describe() == "duration < 18 ∧ purpose = radio/tv → good"
