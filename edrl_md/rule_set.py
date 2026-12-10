"""Zbiór reguł jednej klasy (osobnik w ewolucji) i jego ocena."""

import numpy as np


class RuleSet:
    """Zbiór reguł jednej klasy; przykład jest pokryty, gdy pokrywa go którakolwiek reguła."""

    def __init__(self, rules, target_class):
        self.rules = list(rules)
        self.target_class = target_class

    def covers(self, X):
        """Pokrycie wszystkich wierszy X przez zbiór reguł (lub logiczne)."""
        covered = np.zeros(len(X), dtype=bool)
        for rule in self.rules:
            covered |= rule.covers(X)
        return covered

    def complexity_weight(self):
        """L(RS) – suma wag testów wszystkich reguł."""
        total = 0
        for rule in self.rules:
            total += rule.complexity_weight()
        return total


def count_covered(rule_set, X, is_positive):
    """Liczba pokrytych przykładów pozytywnych i negatywnych: (pos, neg)."""
    covered = rule_set.covers(X)
    pos = int(np.count_nonzero(covered & is_positive))
    neg = int(np.count_nonzero(covered & ~is_positive))
    return pos, neg


def fitness(rule_set, X, is_positive, alpha):
    """Ocena zbioru reguł f = Pr − α·Compl (wzory 3.1, 3.3, 3.4).

    Pr = (pos + NEG − neg) / (POS + NEG), Compl = L(RS) / N + 1 (N – liczba kolumn).
    """
    all_positive = int(np.count_nonzero(is_positive))
    all_negative = len(is_positive) - all_positive

    pos, neg = count_covered(rule_set, X, is_positive)

    accuracy = (pos + all_negative - neg) / (all_positive + all_negative)

    n_attributes = len(X[0])
    complexity = rule_set.complexity_weight() / n_attributes + 1

    return accuracy - alpha * complexity


def prune_rule_set(rule_set, X, is_positive, tau):
    """Nowy zbiór bez reguł pokrywających mniej niż τ·POS przykładów pozytywnych (wzór 3.2)."""
    all_positive = int(np.sum(is_positive))

    kept_rules = []
    for rule in rule_set.rules:
        covered_positive = int(np.sum(rule.covers(X) & is_positive))
        if covered_positive / all_positive >= tau:
            kept_rules.append(rule)

    return RuleSet(kept_rules, rule_set.target_class)
