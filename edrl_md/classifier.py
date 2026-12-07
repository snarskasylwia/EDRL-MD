"""Klasyfikator EDRL-MD w interfejsie scikit-learn (fit / predict).

fit: osobna ewolucja dla każdej klasy -> przycinanie τ -> kolejność reguł (alg. 3.2)
     -> klasa domyślna (wzory 3.9–3.10).
predict: decyduje pierwsza spełniona reguła, a gdy żadna – klasa domyślna.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from edrl_md import settings as defaults
from edrl_md.evolution import EvolutionData, evolve_rule_set
from edrl_md.rule import build_attributes
from edrl_md.rule_set import prune_rule_set
from edrl_md.settings import EvolutionSettings


class EDRLMDClassifier(ClassifierMixin, BaseEstimator):
    """Klasyfikator EDRL-MD: uporządkowana lista reguł + klasa domyślna.

    Wartości domyślne parametrów – edrl_md/settings.py.
    nominal_values – dla każdej kolumny None (liczbowa) albo lista wartości (nominalna);
    feature_names – nazwy kolumn do opisu reguł.
    Po fit: rules_, default_class_, logbooks_ (historia ewolucji każdej klasy).
    """

    def __init__(
        self,
        *,
        population_size=defaults.POPULATION_SIZE,
        max_rules=defaults.MAX_RULES,
        alpha=defaults.ALPHA,
        p_insert_remove=defaults.P_INSERT_REMOVE,
        p_drop=defaults.P_DROP,
        p_mutation=defaults.P_MUTATION,
        p_crossover=defaults.P_CROSSOVER,
        c_max=defaults.C_MAX,
        n_term=defaults.N_TERM,
        tau=defaults.TAU,
        nominal_values=None,
        feature_names=None,
        random_state=None,
    ):
        self.population_size = population_size
        self.max_rules = max_rules
        self.alpha = alpha
        self.p_insert_remove = p_insert_remove
        self.p_drop = p_drop
        self.p_mutation = p_mutation
        self.p_crossover = p_crossover
        self.c_max = c_max
        self.n_term = n_term
        self.tau = tau
        self.nominal_values = nominal_values
        self.feature_names = feature_names
        self.random_state = random_state

    def fit(self, X, y):
        """Uczy reguły dla każdej klasy, ustala ich kolejność i klasę domyślną."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        random_generator = check_random_state(self.random_state)
        names, nominal_values = self._column_description(X)

        settings = EvolutionSettings(
            population_size=self.population_size,
            max_rules=self.max_rules,
            alpha=self.alpha,
            p_insert_remove=self.p_insert_remove,
            p_drop=self.p_drop,
            p_mutation=self.p_mutation,
            p_crossover=self.p_crossover,
            c_max=self.c_max,
            n_term=self.n_term,
        )

        all_rules = []
        self.logbooks_ = {}
        for target_class in self.classes_:
            is_positive = y == target_class
            attributes = build_attributes(X, names, nominal_values, is_positive)
            data = EvolutionData(X, is_positive, attributes, target_class)
            rules, logbook = self._learn_class_rules(data, settings, random_generator)
            all_rules.extend(rules)
            self.logbooks_[target_class] = logbook

        self.rules_ = determine_rule_order(all_rules, X, y)

        self.default_class_ = self._choose_default_class(X, y)
        return self

    def _learn_class_rules(self, data, settings, random_generator):
        """Ewolucja dla jednej klasy + przycinanie τ; zwraca (reguły, logbook)."""
        best, logbook = evolve_rule_set(data, settings, random_generator)
        pruned = prune_rule_set(best, data.X, data.is_positive, self.tau)
        return pruned.rules, logbook

    def _choose_default_class(self, X, y):
        """Najczęstsza klasa wśród przykładów niepokrytych (gdy brak takich – w całych danych)."""
        uncovered = self._uncovered_mask(X)
        if np.any(uncovered):
            return self._most_frequent_class(y[uncovered])
        # wszystkie przykłady pokryte – wzór 3.10 nie jest wtedy określony
        return self._most_frequent_class(y)

    def predict(self, X):
        """Klasa pierwszej spełnionej reguły albo klasa domyślna."""
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        predictions = []
        for example in X:
            predictions.append(self._classify_example(example))
        return np.array(predictions)

    def describe_rules(self, X=None, y=None):
        """Reguły w kolejności sprawdzania; ostatnia linia – klasa domyślna.

        Z danymi (X, y) – pod każdą regułą statystyki jak w Dodatku A rozprawy (rule_statistics).
        """
        check_is_fitted(self)
        lines = []
        for number in range(len(self.rules_)):
            rule = self.rules_[number]
            lines.append(f"{number + 1:>3}. {rule.describe()}")
            if X is not None:
                lines.append("     " + describe_statistics(rule_statistics(rule.covers(X), y, rule.target_class)))
        lines.append(f"     w przeciwnym razie → {self.default_class_}")
        return "\n".join(lines)

    def complexity(self):
        """(liczba reguł, liczba testów); przedział to jeden test."""
        check_is_fitted(self)
        tests = 0
        for rule in self.rules_:
            for i in range(len(rule.attributes)):
                if rule.has_test(i):
                    tests += 1
        return len(self.rules_), tests

    def _column_description(self, X):
        """Nazwy kolumn i opis nominalnych – z parametrów albo domyślne."""
        names = self.feature_names
        if names is None:
            names = []
            for i in range(X.shape[1]):
                names.append(f"x{i}")
        nominal_values = self.nominal_values
        if nominal_values is None:
            nominal_values = [None] * X.shape[1]
        return list(names), list(nominal_values)

    def _classify_example(self, example):
        """Klasa jednego przykładu."""
        for rule in self.rules_:
            if rule.covers_example(example):
                return rule.target_class
        return self.default_class_

    def _uncovered_mask(self, X):
        """True dla przykładów niepokrytych przez żadną regułę."""
        uncovered = np.ones(len(X), dtype=bool)
        for rule in self.rules_:
            uncovered &= ~rule.covers(X)
        return uncovered

    @staticmethod
    def _most_frequent_class(labels):
        """Najczęstsza etykieta (remis – pierwsza alfabetycznie)."""
        classes, counts = np.unique(labels, return_counts=True)
        return classes[np.argmax(counts)]


def rule_statistics(covered, y, target_class):
    """Statystyki reguły jak w Dodatku A rozprawy: pos, neg, czułość, swoistość, skuteczność.

    Reguła liczona osobno na całych danych; skuteczność = (pos + niepokryte przykłady innych klas) / wszystkie.
    """
    y = np.asarray(y)
    is_target = y == target_class
    pos = int(np.sum(covered & is_target))
    neg = int(np.sum(covered & ~is_target))
    n_target = int(np.sum(is_target))
    n_other = len(y) - n_target
    return {
        "pos": pos,
        "neg": neg,
        "sensitivity": pos / n_target,
        "specificity": 1 - neg / n_other,
        "effectiveness": (pos + n_other - neg) / len(y),
    }


def describe_statistics(statistics):
    """Statystyki reguły jako jedna linia tekstu."""
    return (f"pokrywa {statistics['pos']} przykładów swojej klasy i {statistics['neg']} innej; "
            f"czułość {statistics['sensitivity']:.2%}, swoistość {statistics['specificity']:.2%}, "
            f"skuteczność {statistics['effectiveness']:.2%}")


def determine_rule_order(rules, X, y):
    """Kolejność reguł wszystkich klas (alg. 3.2).

    W każdym kroku wybiera regułę pokrywającą najmniej negatywnych w zbiorze roboczym T
    (MinNeg), dopisuje ją na koniec listy i usuwa z T pokryte przez nią przykłady.
    """
    remaining = np.ones(len(X), dtype=bool)
    candidates = list(rules)
    ordered = []

    while len(candidates) > 0:
        best_number = find_least_negative_rule(candidates, X, y, remaining)

        chosen = candidates.pop(best_number)
        ordered.append(chosen)

        # przykłady pokryte przez wybraną regułę wypadają ze zbioru roboczego T
        remaining &= ~chosen.covers(X)

    return ordered


def find_least_negative_rule(candidates, X, y, remaining):
    """Indeks reguły z najmniejszą liczbą negatywnych w T (remis: więcej pozytywnych, potem wcześniejsza)."""
    best_number = 0
    best_negative = None
    best_positive = None
    for number in range(len(candidates)):
        rule = candidates[number]
        covered_in_t = rule.covers(X) & remaining
        negative = int(np.sum(covered_in_t & (y != rule.target_class)))
        positive = int(np.sum(covered_in_t & (y == rule.target_class)))

        if best_negative is None or negative < best_negative:
            is_better = True
        elif negative == best_negative and positive > best_positive:
            is_better = True
        else:
            is_better = False
        if is_better:
            best_number = number
            best_negative = negative
            best_positive = positive
    return best_number
