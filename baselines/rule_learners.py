"""Klasyfikatory regułowe i drzewa do porównania z EDRL-MD.

CART (scikit-learn), RIPPER (wittgenstein) i FIGS (imodels). Każdy ma fit/predict oraz
describe_rules() i complexity() – ten sam interfejs co EDRLMDClassifier.

Kolumny nominalne są w X zapisane numerami. CART i FIGS dostają je zakodowane one-hot,
RIPPER – jako nazwy kategorii (sam obsługuje kategorie).
"""

import re

import numpy as np
import pandas as pd
import wittgenstein as lw
from imodels import FIGSClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils.validation import check_is_fitted


def split_columns(nominal_values):
    """Indeksy kolumn nominalnych i liczbowych."""
    nominal = []
    numeric = []
    for i in range(len(nominal_values)):
        if nominal_values[i] is None:
            numeric.append(i)
        else:
            nominal.append(i)
    return nominal, numeric


def make_preprocessing(nominal_values):
    """ColumnTransformer: one-hot (+ uzupełnienie braków) dla nominalnych, mediana dla braków w liczbowych."""
    nominal, numeric = split_columns(nominal_values)
    nominal_steps = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
    )
    numeric_steps = SimpleImputer(strategy="median")
    return ColumnTransformer([("nominal", nominal_steps, nominal), ("numeric", numeric_steps, numeric)])


def column_description(X, feature_names, nominal_values):
    """Nazwy kolumn i opis nominalnych – podane albo domyślne (x0, x1, ... / wszystkie liczbowe)."""
    n_columns = np.asarray(X).shape[1]
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(n_columns)]
    if nominal_values is None:
        nominal_values = [None] * n_columns
    return list(feature_names), list(nominal_values)


def readable_feature_names(preprocessing, names, nominal_values):
    """Czytelne nazwy kolumn po one-hot, np. „nominal__x1_1.0” -> „purpose = radio/tv”."""
    readable = []
    for raw in preprocessing.get_feature_names_out():
        match = re.match(r"(numeric|nominal)__x(\d+)_?(.*)", raw)
        column = int(match.group(2))
        if match.group(1) == "numeric":
            readable.append(names[column])
        else:
            code = int(float(match.group(3)))
            readable.append(f"{names[column]} = {nominal_values[column][code]}")
    return readable


class PipelineClassifier(ClassifierMixin, BaseEstimator):
    """Wspólna część CART i FIGS: przygotowanie danych + model; klasa potomna podaje _make_model()."""

    def fit(self, X, y):
        """Buduje i uczy potok."""
        self.names_, self.nominal_values_ = column_description(X, self.feature_names, self.nominal_values)
        self.pipeline_ = make_pipeline(make_preprocessing(self.nominal_values_), self._make_model())
        self.pipeline_.fit(X, y)
        self.classes_ = self.pipeline_.classes_
        return self

    def predict(self, X):
        """Przewidywanie potoku."""
        check_is_fitted(self)
        return self.pipeline_.predict(X)

    def _readable_names(self):
        """Czytelne nazwy kolumn widzianych przez model."""
        return readable_feature_names(self.pipeline_[0], self.names_, self.nominal_values_)


class CartClassifier(PipelineClassifier):
    """CART: zachłannie budowane drzewo decyzyjne (kryterium Giniego)."""

    def __init__(self, *, nominal_values=None, feature_names=None, max_depth=None, random_state=None):
        self.nominal_values = nominal_values
        self.feature_names = feature_names
        self.max_depth = max_depth
        self.random_state = random_state

    def _make_model(self):
        return DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)

    def describe_rules(self):
        """Drzewo jako tekst (export_text); każda ścieżka do liścia to reguła."""
        check_is_fitted(self)
        return export_text(self.pipeline_[-1], feature_names=self._readable_names())

    def complexity(self):
        """(liczba liści, suma długości ścieżek do liści)."""
        check_is_fitted(self)
        structure = self.pipeline_[-1].tree_
        to_visit = [(0, 0)]
        leaves = 0
        tests = 0
        while to_visit:
            node, depth = to_visit.pop()
            left = structure.children_left[node]
            right = structure.children_right[node]
            if left == -1:
                leaves += 1
                tests += depth
            else:
                to_visit.append((left, depth + 1))
                to_visit.append((right, depth + 1))
        return leaves, tests


class RipperClassifier(ClassifierMixin, BaseEstimator):
    """RIPPER: reguły dla jednej (domyślnie rzadszej) klasy, budowane sekwencyjnie z przycinaniem.

    Druga klasa jest domyślna.
    """

    def __init__(self, *, nominal_values=None, feature_names=None, pos_class=None, random_state=None):
        self.nominal_values = nominal_values
        self.feature_names = feature_names
        self.pos_class = pos_class
        self.random_state = random_state

    def fit(self, X, y):
        """Uczy RIPPER-a (wittgenstein)."""
        y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)

        if self.pos_class is None:
            self.pos_class_ = self.classes_[np.argmin(counts)]
        else:
            self.pos_class_ = self.pos_class
        for label in self.classes_:
            if label != self.pos_class_:
                self.default_class_ = label

        table = self._to_table(X)

        self.model_ = lw.RIPPER(random_state=self.random_state)
        self.model_.fit(table, y, pos_class=self.pos_class_)
        return self

    def predict(self, X):
        """Klasa pozytywna, gdy pasuje któraś reguła, w przeciwnym razie domyślna."""
        check_is_fitted(self)
        fired = self.model_.predict(self._to_table(X))
        predictions = []
        for is_positive in fired:
            if is_positive:
                predictions.append(self.pos_class_)
            else:
                predictions.append(self.default_class_)
        return np.array(predictions)

    def describe_rules(self):
        """Reguły jako tekst."""
        check_is_fitted(self)
        return f"{self.model_.ruleset_} → {self.pos_class_}, w przeciwnym razie → {self.default_class_}"

    def complexity(self):
        """(liczba reguł, liczba warunków)."""
        check_is_fitted(self)
        rules = self.model_.ruleset_.rules
        tests = 0
        for rule in rules:
            tests += len(rule.conds)
        return len(rules), tests

    def _to_table(self, X):
        """Tabela pandas z nazwami kategorii zamiast numerów."""
        X = np.asarray(X, dtype=float)
        names, nominal_values = column_description(X, self.feature_names, self.nominal_values)
        table = pd.DataFrame(X, columns=names)

        for i in range(len(nominal_values)):
            values = nominal_values[i]
            if values is None:
                continue
            # -1 = brak wartości dla pd.Categorical.from_codes
            codes = np.nan_to_num(X[:, i], nan=-1).astype(int)
            table[names[i]] = pd.Categorical.from_codes(codes, values).astype(str)
        return table


class FigsClassifier(PipelineClassifier):
    """FIGS: suma kilku małych drzew; liczba podziałów ograniczona przez max_rules."""

    def __init__(self, *, nominal_values=None, feature_names=None, max_rules=12, random_state=None):
        self.nominal_values = nominal_values
        self.feature_names = feature_names
        self.max_rules = max_rules
        self.random_state = random_state

    def _make_model(self):
        return FIGSClassifier(max_rules=self.max_rules, random_state=self.random_state)

    def describe_rules(self):
        """Drzewa FIGS jako tekst z czytelnymi nazwami kolumn."""
        check_is_fitted(self)
        readable = self._readable_names()
        text = str(self.pipeline_[-1])

        def replace(match):
            return readable[int(match.group(1))]

        return re.sub(r"\bX(\d+)\b", replace, text)

    def complexity(self):
        """(None, liczba podziałów) – FIGS nie tworzy listy reguł."""
        check_is_fitted(self)
        return None, self.pipeline_[-1].complexity_
