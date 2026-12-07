import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state


class RandomClassifier(ClassifierMixin, BaseEstimator):
    """Losuje klasę z równymi szansami, bez patrzenia na cechy – dolna granica jakości."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        """Zapamiętuje klasy."""
        self.classes_ = np.unique(y)
        self._random_generator = check_random_state(self.random_state)
        return self

    def predict(self, X):
        """Losowe klasy dla przykładów X."""
        return self._random_generator.choice(self.classes_, size=len(X))

    def describe_rules(self):
        """Brak reguł – pusty tekst (wspólny interfejs ze skryptami)."""
        return ""

    def complexity(self):
        """Brak reguł i warunków – (None, None)."""
        return None, None
