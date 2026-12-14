"""Data tests: loading, and agreement of the datasets with the reference (rules from Appendix A)."""

import numpy as np
import pandas as pd
import pytest

from edrl_md.data import DATA_FOLDER, load_dataset, prepare_features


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
