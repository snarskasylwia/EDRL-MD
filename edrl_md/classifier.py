"""EDRL-MD classifier with the scikit-learn interface (fit / predict).

fit: a separate evolution for each class -> τ pruning -> rule order (Alg. 3.2)
     -> default class (Eqs. 3.9–3.10).
predict: the first satisfied rule decides; if none – the default class.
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
    """EDRL-MD classifier: an ordered list of rules + a default class.

    Default parameter values – edrl_md/settings.py.
    n_threads – OpenMP threads for evaluating the individuals (kernel openmp_counting.pyx);
    the rules are the same for any value.
    skip_majority_class – True: no rules for the most frequent class, which becomes the default
    class (p. 77; the dissertation does this for shuttle, Appendix A).
    nominal_values – for each column None (numeric) or the list of its values (nominal);
    feature_names – column names used in rule descriptions.
    After fit: rules_, default_class_, logbooks_ (evolution history of each class).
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
        n_threads=defaults.N_THREADS,
        skip_majority_class=False,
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
        self.n_threads = n_threads
        self.skip_majority_class = skip_majority_class
        self.nominal_values = nominal_values
        self.feature_names = feature_names
        self.random_state = random_state

    def fit(self, X, y):
        """Learns rules for each class, sets their order and the default class."""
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
            n_threads=self.n_threads,
        )

        all_rules = []
        self.logbooks_ = {}
        # Option from p. 77: the most frequent class without an evolution (None = every class).
        skipped_class = self._most_frequent_class(y) if self.skip_majority_class else None
        target_classes = [c for c in self.classes_ if c != skipped_class]
        for target_class in target_classes:
            # Seed of the Numba generator for this evolution, drawn from random_state.
            seed = int(random_generator.randint(2**31 - 1))
            rules, logbook = self._learn_class_rules(X, y == target_class, names, nominal_values, target_class,
                                                     settings, seed)
            all_rules.extend(rules)
            self.logbooks_[target_class] = logbook

        self.rules_ = determine_rule_order(all_rules, X, y)

        if skipped_class is not None:
            self.default_class_ = skipped_class
        else:
            self.default_class_ = self._choose_default_class(X, y)
        return self

    def _learn_class_rules(self, X, is_positive, names, nominal_values, target_class, settings, seed):
        """Evolution for one class + τ pruning; returns (rules, logbook)."""
        # Boundary thresholds depend on the class, so the column description is built per class.
        attributes = build_attributes(X, names, nominal_values, is_positive)
        data = EvolutionData(X, is_positive, attributes, target_class)
        best, logbook = evolve_rule_set(data, settings, seed)
        pruned = prune_rule_set(best, data.X, data.is_positive, self.tau)
        return pruned.rules, logbook

    def _choose_default_class(self, X, y):
        """Most frequent class among uncovered examples (if there are none – in the whole data)."""
        uncovered = self._uncovered_mask(X)
        if np.any(uncovered):
            return self._most_frequent_class(y[uncovered])
        # all examples covered – Eq. 3.10 is undefined in that case
        return self._most_frequent_class(y)

    def predict(self, X):
        """Class of the first satisfied rule, or the default class."""
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        predictions = []
        for example in X:
            predictions.append(self._classify_example(example))
        return np.array(predictions)

    def describe_rules(self, X=None, y=None):
        """Rules in the order they are checked; the last line is the default class.

        With data (X, y) – statistics under each rule, as in Appendix A of the dissertation (rule_statistics).
        """
        check_is_fitted(self)
        lines = []
        for number in range(len(self.rules_)):
            rule = self.rules_[number]
            lines.append(f"{number + 1:>3}. {rule.describe()}")
            if X is not None:
                lines.append("     " + describe_statistics(rule_statistics(rule.covers(X), y, rule.target_class)))
        lines.append(f"     otherwise → {self.default_class_}")
        return "\n".join(lines)

    def complexity(self):
        """(number of rules, number of tests); an interval counts as one test."""
        check_is_fitted(self)
        tests = 0
        for rule in self.rules_:
            for i in range(len(rule.attributes)):
                if rule.has_test(i):
                    tests += 1
        return len(self.rules_), tests

    def _column_description(self, X):
        """Column names and nominal values – from the parameters or defaults."""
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
        """Class of one example."""
        for rule in self.rules_:
            if rule.covers_example(example):
                return rule.target_class
        return self.default_class_

    def _uncovered_mask(self, X):
        """True for examples covered by no rule."""
        uncovered = np.ones(len(X), dtype=bool)
        for rule in self.rules_:
            uncovered &= ~rule.covers(X)
        return uncovered

    @staticmethod
    def _most_frequent_class(labels):
        """Most frequent label (tie – the first alphabetically)."""
        classes, counts = np.unique(labels, return_counts=True)
        return classes[np.argmax(counts)]


def rule_statistics(covered, y, target_class):
    """Rule statistics as in Appendix A of the dissertation: pos, neg, sensitivity, specificity, effectiveness.

    The rule is evaluated alone on the whole data; effectiveness = (pos + uncovered examples of other classes) / all.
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
    """Rule statistics as one line of text."""
    return (f"covers {statistics['pos']} examples of its class and {statistics['neg']} of others; "
            f"sensitivity {statistics['sensitivity']:.2%}, specificity {statistics['specificity']:.2%}, "
            f"effectiveness {statistics['effectiveness']:.2%}")


def determine_rule_order(rules, X, y):
    """Order of the rules of all classes (Alg. 3.2).

    In each step picks the rule covering the fewest negatives in the working set T
    (MinNeg), appends it to the list and removes the examples it covers from T.
    """
    remaining = np.ones(len(X), dtype=bool)
    candidates = list(rules)
    ordered = []

    while len(candidates) > 0:
        best_number = find_least_negative_rule(candidates, X, y, remaining)

        chosen = candidates.pop(best_number)
        ordered.append(chosen)

        # examples covered by the chosen rule leave the working set T
        remaining &= ~chosen.covers(X)

    return ordered


def find_least_negative_rule(candidates, X, y, remaining):
    """Index of the rule with the fewest negatives in T (tie: more positives, then the earlier one)."""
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
