"""Testy klasyfikatorów porównawczych."""

import numpy as np

from baselines.classifiers import MajorityClassifier
from baselines.rule_learners import CartClassifier, RipperClassifier
from edrl_md.data import load_dataset


def test_majority_predicts_most_frequent_class():
    model = MajorityClassifier().fit(np.zeros((3, 1)), ["good", "bad", "good"])
    assert model.predict(np.zeros((2, 1))).tolist() == ["good", "good"]
    assert model.complexity() == (None, None)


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
