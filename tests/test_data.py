"""Data tests: loading, and agreement of the datasets with the reference (rules from Appendix A)."""

import numpy as np
import pandas as pd
import pytest

from edrl_md import data
from edrl_md.data import DATA_FOLDER, holdout_split, load_dataset, prepare_features


def count(covered, y, label):
    """Number of covered examples of class label."""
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


@pytest.mark.skipif(not (DATA_FOLDER / "diabetes.arff").exists(), reason="no file data/diabetes.arff")
def test_diabetes_matches_reference():
    dataset = load_dataset("diabetes")
    X, y = dataset.X, dataset.y
    assert X.shape == (768, 8)
    covered = (X[:, 1] > 127.5) & (X[:, 5] > 29.95)  # x2 > 127.5 ∧ x6 > 29.95 → 1 (Appendix A.6)
    assert (count(covered, y, "tested_positive"), count(covered, y, "tested_negative")) == (150, 57)



@pytest.mark.skipif(not (DATA_FOLDER / "shuttle.arff").exists(), reason="no file data/shuttle.arff")
def test_shuttle_matches_uci_files():
    dataset = load_dataset("shuttle")
    assert dataset.X.shape == (58000, 9)  # 9 attributes as in the dissertation (p. 126) and the UCI description
    [(train_rows, test_rows)] = holdout_split(dataset)
    assert (len(train_rows), len(test_rows)) == (43500, 14500)
    # Class counts of the training part – as in the UCI file shuttle.trn.
    labels, counts = np.unique(dataset.y[train_rows], return_counts=True)
    assert dict(zip(labels, counts)) == {"1": 34108, "2": 37, "3": 132, "4": 6748, "5": 2458, "6": 6, "7": 11}


# Datasets of section 6.8 – numbers from Table 6.1 of the dissertation (p. 110): examples (training, test),
# numeric attributes, nominal attributes, classes. hypothyroid: the dissertation gives 3773 training examples,
# the UCI file ann-train.data has 3772.
TABLE_6_1 = {"page": (5473, 0, 10, 0, 5), "segmentation": (2310, 0, 19, 0, 7), "hypothyroid": (3772, 3428, 6, 15, 3),
             "cmc": (1473, 0, 2, 7, 3), "satimage": (4435, 2000, 36, 0, 6)}


@pytest.mark.parametrize("name", TABLE_6_1)
def test_datasets_of_section_6_8_match_table_6_1(name):
    if not (DATA_FOLDER / f"{name}.arff").exists():
        pytest.skip(f"no file data/{name}.arff")
    dataset = load_dataset(name)
    split = holdout_split(dataset)
    n_train, n_test = (len(split[0][0]), len(split[0][1])) if split else (len(dataset.y), 0)
    n_numeric = sum(values is None for values in dataset.nominal_values)
    assert (n_train, n_test, n_numeric, len(dataset.nominal_values) - n_numeric,
            len(np.unique(dataset.y))) == TABLE_6_1[name]


def test_holdout_split_takes_last_rows_as_test(monkeypatch):
    monkeypatch.setitem(data.TEST_SIZES, "shuttle", 25)
    dataset = data.Dataset("shuttle", np.zeros((100, 1)), np.zeros(100), ["x"], [None], "")
    [(train_rows, test_rows)] = holdout_split(dataset)
    assert train_rows.tolist() == list(range(75)) and test_rows.tolist() == list(range(75, 100))
    german = data.Dataset("german", np.zeros((10, 1)), np.zeros(10), ["x"], [None], "")
    assert holdout_split(german) is None
