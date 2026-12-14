import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state


class RandomClassifier(ClassifierMixin, BaseEstimator):
    """Draws a class with equal chances, ignoring the features – a lower bound of quality."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        """Stores the classes."""
        self.classes_ = np.unique(y)
        self._random_generator = check_random_state(self.random_state)
        return self

    def predict(self, X):
        """Random classes for the examples in X."""
        return self._random_generator.choice(self.classes_, size=len(X))

    def describe_rules(self):
        """No rules – empty text (common interface used by the scripts)."""
        return ""

    def complexity(self):
        """No rules and no conditions – (None, None)."""
        return None, None
