"""Rule set of one class (an individual of the evolution) and its fitness."""

import numpy as np


class RuleSet:
    """Rule set of one class; an example is covered when any of the rules covers it."""

    def __init__(self, rules, target_class):
        self.rules = list(rules)
        self.target_class = target_class

    def covers(self, X):
        """Coverage of all rows of X by the rule set (logical OR of the rules)."""
        covered = np.zeros(len(X), dtype=bool)
        for rule in self.rules:
            covered |= rule.covers(X)
        return covered

    def complexity_weight(self):
        """L(RS) – sum of the test weights of all rules."""
        total = 0
        for rule in self.rules:
            total += rule.complexity_weight()
        return total


def rule_set_fingerprint(rule_set):
    """Fingerprint of the rule set: the fingerprints of its rules (Rule.fingerprint) as a tuple.

    Same fingerprint = same rules, so the same fitness and coverage (used by tests).
    """
    keys = []
    for rule in rule_set.rules:
        keys.append(rule.fingerprint())
    return tuple(keys)


def count_covered(rule_set, X, is_positive):
    """Number of covered positive and negative examples: (pos, neg)."""
    covered = rule_set.covers(X)
    pos = int(np.count_nonzero(covered & is_positive))
    neg = int(np.count_nonzero(covered & ~is_positive))
    return pos, neg


def fitness(rule_set, X, is_positive, alpha):
    """Fitness of the rule set f = Pr − α·Compl (Eqs. 3.1, 3.3, 3.4).

    Pr = (pos + NEG − neg) / (POS + NEG), Compl = L(RS) / N + 1 (N – number of columns).
    """
    pos, neg = count_covered(rule_set, X, is_positive)
    all_positive = int(np.count_nonzero(is_positive))
    return fitness_from_counts(rule_set, pos, neg, all_positive, len(is_positive) - all_positive, len(X[0]), alpha)


def fitness_from_counts(rule_set, pos, neg, all_positive, all_negative, n_attributes, alpha):
    """Fitness f = Pr − α·Compl from ready counts pos and neg (Eqs. 3.1, 3.3, 3.4).

    The evolution computes the same formula (store_scores in evolution.py) from the OpenMP kernel counts.
    """
    accuracy = (pos + all_negative - neg) / (all_positive + all_negative)
    complexity = rule_set.complexity_weight() / n_attributes + 1
    return accuracy - alpha * complexity


def prune_rule_set(rule_set, X, is_positive, tau):
    """New rule set without the rules covering fewer than τ·POS positive examples (Eq. 3.2)."""
    all_positive = int(np.sum(is_positive))

    kept_rules = []
    for rule in rule_set.rules:
        covered_positive = int(np.sum(rule.covers(X) & is_positive))
        if covered_positive / all_positive >= tau:
            kept_rules.append(rule)

    return RuleSet(kept_rules, rule_set.target_class)
