"""Loading datasets (ARFF files from data/ or OpenML) into a Dataset object.

Nominal columns are encoded as category numbers (in the order of the ARFF header),
missing values are NaN.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import arff
from sklearn.datasets import fetch_openml


@dataclass
class Dataset:
    """Loaded dataset: X (numbers), y (classes), column names, nominal column values and dataset description."""

    name: str
    X: np.ndarray
    y: np.ndarray
    names: list
    nominal_values: list
    description: str


def prepare_features(X_table):
    """pandas table -> (X, names, nominal_values); categories turned into numbers, missing values into NaN."""
    names = list(X_table.columns)
    columns = []
    nominal_values = []

    for name in names:
        column = X_table[name]

        if pd.api.types.is_numeric_dtype(column):
            columns.append(column.to_numpy(dtype=float))
            nominal_values.append(None)
        else:
            categories = column.astype("category")
            codes = categories.cat.codes.to_numpy(dtype=float)
            # pandas encodes a missing value as -1
            codes[codes == -1] = np.nan
            columns.append(codes)
            nominal_values.append(list(categories.cat.categories))

    X = np.column_stack(columns)
    return X, names, nominal_values


def load_openml(name, version=1, target_column=None):
    """Dataset from OpenML (scikit-learn fetch_openml); a copy stays in the on-disk cache."""
    if target_column is None:
        target_column = "default-target"

    dataset = fetch_openml(name, version=version, as_frame=True, target_column=target_column)

    y = dataset.target.to_numpy()
    X, names, nominal_values = prepare_features(dataset.data)
    return Dataset(name, X, y, names, nominal_values, dataset.DESCR)


# The data/ folder of the project – independent of the working directory.
DATA_FOLDER = Path(__file__).parent.parent / "data"


def load_dataset(name):
    """Dataset from data/<name>.arff, or from OpenML when the file is missing."""
    path = DATA_FOLDER / f"{name}.arff"
    if path.exists():
        return load_arff(path, name)
    return load_openml(name)


# Datasets evaluated on a separate test set in the dissertation (not by cross-validation):
# name -> number of test examples. The test rows are the last rows of the file, as in the UCI files
# (shuttle: shuttle.trn + shuttle.tst, 43,500 + 14,500 examples, p. 126; Table 6.1, p. 110).
TEST_SIZES = {"shuttle": 14500, "hypothyroid": 3428, "satimage": 2000}

# Datasets without rules for the most frequent class, which is the default class – as in the
# dissertation (p. 77; Appendix A.11: shuttle has no rules for class 1). Passed to the classifier
# as skip_majority_class.
SKIP_MAJORITY_CLASS = {"shuttle"}


def holdout_split(dataset):
    """Original training/test split for datasets in TEST_SIZES, None for the others.

    The last TEST_SIZES[name] rows are the test part. Returned as a one-element list
    [(training rows, test rows)], which cross_validate accepts as cv.
    """
    if dataset.name not in TEST_SIZES:
        return None
    n_rows = len(dataset.y)
    n_train = n_rows - TEST_SIZES[dataset.name]
    return [(np.arange(0, n_train), np.arange(n_train, n_rows))]


def load_arff(path, name=None):
    """Dataset from an ARFF file; the last column is the class, comments (%) are the description."""
    data, meta = arff.loadarff(path)
    table = pd.DataFrame(data)

    for column_name in meta.names():
        column_type, values = meta[column_name]
        if column_type == "nominal":
            table[column_name] = to_category(table[column_name], values)

    names_all = meta.names()
    class_name = names_all[-1]
    y = table[class_name].astype(str).to_numpy()
    X, names, nominal_values = prepare_features(table.drop(columns=[class_name]))
    if name is None:
        name = Path(path).stem
    return Dataset(name, X, y, names, nominal_values, read_arff_comments(path))


def to_category(column, values):
    """Nominal column from bytes (scipy.io.arff) to a category type, value order from the header."""
    text = column.str.decode("utf-8")
    return pd.Categorical(text, categories=list(values))


def read_arff_comments(path):
    """Comment lines of an ARFF file (starting with %) as one text."""
    lines = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.startswith("%"):
                lines.append(line[1:].rstrip())
    return "\n".join(lines)
