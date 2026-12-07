"""Wczytywanie zbiorów danych (pliki ARFF z data/ albo OpenML) do obiektu Dataset.

Kolumny nominalne są kodowane numerami kategorii (w kolejności z nagłówka ARFF),
brak wartości to NaN.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import arff
from sklearn.datasets import fetch_openml


@dataclass
class Dataset:
    """Wczytany zbiór: X (liczby), y (klasy), nazwy kolumn, opis kolumn nominalnych i opis zbioru."""

    name: str
    X: np.ndarray
    y: np.ndarray
    names: list
    nominal_values: list
    description: str


def prepare_features(X_table):
    """Tabela pandas -> (X, names, nominal_values); kategorie zamienione na numery, brak wartości na NaN."""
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
            # pandas koduje brak wartości jako -1
            codes[codes == -1] = np.nan
            columns.append(codes)
            nominal_values.append(list(categories.cat.categories))

    X = np.column_stack(columns)
    return X, names, nominal_values


def load_openml(name, version=1, target_column=None):
    """Zbiór z OpenML (scikit-learn fetch_openml); kopia zostaje w pamięci podręcznej na dysku."""
    if target_column is None:
        target_column = "default-target"

    dataset = fetch_openml(name, version=version, as_frame=True, target_column=target_column)

    y = dataset.target.to_numpy()
    X, names, nominal_values = prepare_features(dataset.data)
    return Dataset(name, X, y, names, nominal_values, dataset.DESCR)


# Folder data/ w katalogu projektu – niezależnie od folderu uruchomienia.
DATA_FOLDER = Path(__file__).parent.parent / "data"


def load_dataset(name):
    """Zbiór z pliku data/<name>.arff, a gdy go nie ma – z OpenML."""
    path = DATA_FOLDER / f"{name}.arff"
    if path.exists():
        return load_arff(path, name)
    return load_openml(name)


def load_arff(path, name=None):
    """Zbiór z pliku ARFF; ostatnia kolumna to klasa, komentarze (%) to opis zbioru."""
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
    """Kolumna nominalna z bajtów (scipy.io.arff) na typ category z kolejnością wartości z nagłówka."""
    text = column.str.decode("utf-8")
    return pd.Categorical(text, categories=list(values))


def read_arff_comments(path):
    """Linie komentarza pliku ARFF (zaczynające się od %) jako jeden tekst."""
    lines = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.startswith("%"):
                lines.append(line[1:].rstrip())
    return "\n".join(lines)
