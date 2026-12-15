"""Data tests: loading, and agreement of the datasets with the reference (rules from Appendix A)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from edrl_md import data
from edrl_md.data import DATA_FOLDER, holdout_split, load_dataset, prepare_features


def count(covered, y, label):
    """How many of the covered examples have the class label."""
    return int(np.sum(covered & (y == label)))


def test_prepare_features_codes_categories():
    table = pd.DataFrame({
        "duration": [6, 48, 12],
        "purpose": pd.Categorical(["radio/tv", "radio/tv", "education"],
                                  categories=["new car", "radio/tv", "education"]),
    })
    X, names, nominal_values = prepare_features(table)
    assert X.tolist() == [[6, 1], [48, 1], [12, 2]]
    assert nominal_values == [None, ["new car", "radio/tv", "education"]]


def test_german_matches_reference():
    dataset = load_dataset("german")
    X, y = dataset.X, dataset.y
    assert X.shape == (1000, 24)
    covered = (X[:, 0] > 2.5) & (X[:, 5] > 2.5)  # A1 > 2.5 ∧ A6 > 2.5 → GOOD (Appendix A.2)
    assert (count(covered, y, "good"), count(covered, y, "bad")) == (335, 41)


def test_heart_matches_reference():
    dataset = load_dataset("heart-statlog")
    X, y = dataset.X, dataset.y
    assert X.shape == (270, 13)
    covered = (X[:, 2] < 3.5) & (X[:, 9] < 1.95)  # A3 < 3.5 ∧ A10 < 1.95 → ABSENT (Appendix A.4)
    assert (count(covered, y, "absent"), count(covered, y, "present")) == (106, 19)


@pytest.mark.skipif(not (DATA_FOLDER / "diabetes.arff").exists(), reason="file data/diabetes.arff is missing")
def test_diabetes_matches_reference():
    dataset = load_dataset("diabetes")
    X, y = dataset.X, dataset.y
    assert X.shape == (768, 8)
    covered = (X[:, 1] > 127.5) & (X[:, 5] > 29.95)  # x2 > 127.5 ∧ x6 > 29.95 → 1 (Appendix A.6)
    assert (count(covered, y, "tested_positive"), count(covered, y, "tested_negative")) == (150, 57)


def fake_shuttle():
    """A small table shaped like the fetch_ucirepo result (data.features, data.targets)."""
    features = pd.DataFrame({"A1": [50, 55, 60, 65], "A2": [0, -3, 2, 1]})
    targets = pd.DataFrame({"class": [1, 1, 4, 5]})
    return SimpleNamespace(data=SimpleNamespace(features=features, targets=targets),
                           metadata={"abstract": "description"})


def test_load_dataset_takes_shuttle_from_uci(monkeypatch):
    # monkeypatch replaces the download with a small table for this test.
    monkeypatch.setattr(data, "fetch_ucirepo", lambda id: fake_shuttle())
    dataset = load_dataset("shuttle")
    assert dataset.X.shape == (4, 2)
    assert dataset.y.tolist() == [1, 1, 4, 5]
    assert dataset.names == ["A1", "A2"] and dataset.nominal_values == [None, None]


def test_holdout_split_sizes_and_class_proportions(monkeypatch):
    monkeypatch.setitem(data.TEST_SIZES, "shuttle", 25)
    y = np.array(["a"] * 80 + ["b"] * 20)
    dataset = data.Dataset("shuttle", np.zeros((100, 1)), y, ["x"], [None], "")
    [(train_rows, test_rows)] = holdout_split(dataset, seed=1)
    assert len(test_rows) == 25 and len(train_rows) == 75
    assert sorted(np.concatenate([train_rows, test_rows]).tolist()) == list(range(100))
    assert np.sum(y[test_rows] == "b") == 5  # 20% of class "b" in the test part too
    german = data.Dataset("german", np.zeros((10, 1)), y[:10], ["x"], [None], "")
    assert holdout_split(german, seed=1) is None
