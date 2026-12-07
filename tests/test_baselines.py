"""Testy klasyfikatorów porównawczych."""

import numpy as np

from baselines.classifiers import RandomClassifier
from baselines.rule_learners import CartClassifier, RipperClassifier
from edrl_md.data import load_dataset


def test_random_is_repeatable_and_uses_known_classes():
    X, y = np.zeros((4, 1)), ["good", "bad", "good", "bad"]
    first = RandomClassifier(random_state=1).fit(X, y).predict(np.zeros((20, 1)))
    second = RandomClassifier(random_state=1).fit(X, y).predict(np.zeros((20, 1)))
    assert first.tolist() == second.tolist()  # to samo ziarno -> te same losowania
    assert set(first) <= {"good", "bad"}
    assert RandomClassifier().complexity() == (None, None)


def test_cart_stump_has_two_rules():
    dataset = load_dataset("heart-statlog")
    model = CartClassifier(feature_names=dataset.names, max_depth=1, random_state=1).fit(dataset.X, dataset.y)
    assert model.complexity() == (2, 2)  # 2 liście, każdy 1 test na ścieżce
    assert "class:" in model.describe_rules()


def test_ripper_complexity_and_description():
    dataset = load_dataset("heart-statlog")
    model = RipperClassifier(feature_names=dataset.names, random_state=1).fit(dataset.X, dataset.y)
    n_rules, n_tests = model.complexity()
    assert n_rules >= 1
    assert n_tests >= n_rules
    assert "w przeciwnym razie" in model.describe_rules()
