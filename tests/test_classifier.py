"""Testy klasyfikatora EDRL-MD (fit / predict, powtarzalność, kolejność reguł)."""

import numpy as np
import pytest
from sklearn.model_selection import cross_val_score

from conftest import make_rule
from edrl_md import EDRLMDClassifier, determine_rule_order, rule_statistics
from edrl_md.data import load_dataset


@pytest.fixture(scope="module")
def heart():
    """heart-statlog – wczytany raz dla wszystkich testów w tym pliku."""
    return load_dataset("heart-statlog")


def make_classifier(dataset):
    """Mały i szybki EDRL-MD (krótka ewolucja) – do testów, nie do eksperymentów."""
    return EDRLMDClassifier(population_size=10, n_term=3, feature_names=dataset.names,
                            nominal_values=dataset.nominal_values, random_state=1)


def test_predict_returns_known_classes(heart):
    model = make_classifier(heart).fit(heart.X, heart.y)
    predictions = model.predict(heart.X)
    assert len(predictions) == len(heart.y)
    assert set(predictions) <= set(heart.y)  # <= dla zbiorów: „jest podzbiorem”


def test_same_random_state_gives_same_rules(heart):
    first = make_classifier(heart).fit(heart.X, heart.y)
    second = make_classifier(heart).fit(heart.X, heart.y)
    assert first.describe_rules() == second.describe_rules()


def test_complexity_counts_rules(heart):
    model = make_classifier(heart).fit(heart.X, heart.y)
    n_rules, n_tests = model.complexity()
    assert n_rules == len(model.rules_)
    assert n_tests >= n_rules


def test_works_with_cross_validation(heart):
    scores = cross_val_score(make_classifier(heart), heart.X, heart.y, cv=3)
    assert np.all(scores > 0.5)


def test_rule_order_from_docstring_example(example):
    attributes = example["attributes"]
    a = make_rule(attributes, upper=1)                                   # duration < 18 → good
    b = make_rule(attributes, purpose=["radio/tv"])                      # purpose = radio/tv → good
    c = make_rule(attributes, purpose=["education"])                     # purpose = education → good
    d = make_rule(attributes, "bad", lower=1, upper=2, purpose=["radio/tv"])  # 18 < duration < 54 ∧ radio/tv → bad
    ordered = determine_rule_order([b, a, c, d], example["X"], example["y"])
    assert ordered == [a, c, d, b]


def test_rule_statistics_match_reference_example():
    # german, reguła A.2 R2 z rozprawy: 700 good, 300 bad; pokrywa 335 good i 41 bad
    y = np.array(["good"] * 700 + ["bad"] * 300)
    covered = np.zeros(1000, dtype=bool)
    covered[:335] = True        # 335 pokrytych „good”
    covered[700:741] = True     # 41 pokrytych „bad”
    statistics = rule_statistics(covered, y, "good")
    assert (statistics["pos"], statistics["neg"]) == (335, 41)
    assert round(statistics["sensitivity"] * 100, 2) == 47.86
    assert round(statistics["specificity"] * 100, 2) == 86.33
    assert round(statistics["effectiveness"] * 100, 2) == 59.40
