import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state


class NoRulesMixin:
    """describe_rules() i complexity() dla klasyfikatorów bez reguł – wspólny interfejs ze skryptami."""

    def describe_rules(self):
        """Brak reguł – pusty tekst."""
        return ""

    def complexity(self):
        """(None, None)."""
        return None, None


class MajorityClassifier(NoRulesMixin, ClassifierMixin, BaseEstimator):

    """Zawsze przewiduje najczęstszą klasę z danych uczących."""

    def fit(self, X, y):
        """Zapamiętuje najczęstszą klasę."""
        self.classes_, counts = np.unique(y, return_counts=True)

        self.majority_class_ = self.classes_[np.argmax(counts)]

        return self

    def predict(self, X):
        """Najczęstsza klasa dla każdego przykładu."""
        return np.full(len(X), self.majority_class_)


class RandomClassifier(NoRulesMixin, ClassifierMixin, BaseEstimator):
    """Losuje klasę: z równymi szansami albo (proportional=True) według częstości w danych uczących."""

    def __init__(self, proportional=False, random_state=None):

        self.proportional = proportional
        self.random_state = random_state

    def fit(self, X, y):
        """Zapamiętuje klasy i prawdopodobieństwa ich wylosowania."""
        self.classes_, counts = np.unique(y, return_counts=True)

        if self.proportional:
            self.class_probabilities_ = counts / counts.sum()
        else:
            class_count = len(self.classes_)
            self.class_probabilities_ = np.full(class_count, 1 / class_count)

        self._random_generator = check_random_state(self.random_state)

        return self

    def predict(self, X):
        """Losowe klasy dla przykładów X."""


        return self._random_generator.choice(
            self.classes_, size=len(X), p=self.class_probabilities_
        )
