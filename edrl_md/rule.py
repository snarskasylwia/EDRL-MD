"""EDRL-MD decision rule and description of the data columns.

A test on a numeric column is an interval between two boundary thresholds (stored as
threshold numbers in a list); a test on a nominal column is a set of allowed values
(a list of True/False flags). A missing value in an example does not block coverage.
"""

import math
import numpy as np

TWO_SIDED_TEST_WEIGHT = 1
ONE_SIDED_TEST_WEIGHT = 0.5
NOMINAL_TEST_WEIGHT = 1

last_missing = None


def compute_boundary_thresholds(values, is_positive):
    """Boundary thresholds of a numeric column: midpoints between consecutive values where the class changes.

    Returns a list from -inf to +inf, e.g. duration [6, 48, 12, 24, 60] with classes
    [T, F, T, F, T] -> [-inf, 18, 54, inf].
    """
    classes_at_value = {}

    for value, is_positive_example in zip(values, is_positive):
        if math.isnan(value):
            continue

        if value not in classes_at_value:
            classes_at_value[value] = set()

        classes_at_value[value].add(bool(is_positive_example))


    sorted_values = sorted(classes_at_value)
    thresholds = [-math.inf]

    for i in range(len(sorted_values) - 1):
        left = sorted_values[i]
        right = sorted_values[i + 1]

        left_has_positive = True in classes_at_value[left]
        left_has_negative = False in classes_at_value[left]
        right_has_positive = True in classes_at_value[right]
        right_has_negative = False in classes_at_value[right]

        if (left_has_positive and right_has_negative) or (left_has_negative and right_has_positive):
            thresholds.append((left + right) / 2)

    thresholds.append(math.inf)
    return thresholds


def missing_values(X):
    """Missing values (NaN) of X: (missing mask, whether each column has any); computed once per X object."""
    global last_missing
    if last_missing is not None and last_missing[0] is X:
        return last_missing[1], last_missing[2]

    missing = np.isnan(X)
    column_has_missing = missing.any(axis=0)
    last_missing = (X, missing, column_has_missing)
    return missing, column_has_missing


class Attribute:
    """Column description: name and thresholds (numeric column) or list of values (nominal)."""

    def __init__(self, name, thresholds=None, values=None):
        self.name = name
        self.thresholds = thresholds
        self.values = values

    def is_numeric(self):
        """True for a numeric column."""
        return self.thresholds is not None


def build_attributes(X, names, nominal_values, is_positive):
    """Descriptions of all columns; thresholds computed with respect to the positive class."""
    attributes = []
    for i in range(len(names)):
        if nominal_values[i] is None:
            thresholds = compute_boundary_thresholds(X[:, i].tolist(), is_positive)
            attributes.append(Attribute(names[i], thresholds=thresholds))
        else:
            attributes.append(Attribute(names[i], values=nominal_values[i]))
    return attributes


class Rule:
    """Rule: a conjunction of tests on columns and the class it predicts.

    Numeric column i: test lower[i] < x < upper[i] (threshold numbers; 0 and the last one = no bound).
    Nominal column i: flags[i] – which values are allowed (all True = no test).
    lower, upper, flags, nominal_columns are passed only by copy(); without them the rule starts with no tests.
    nominal_columns – numbers of the nominal columns; only they have flags (numeric: flags[i] = None).

    Coverage and complexity weight are cached together with the rule fingerprint; changing
    thresholds or flags changes the fingerprint, so the operators never have to clear anything.
    """

    def __init__(self, attributes, target_class, lower=None, upper=None, flags=None, nominal_columns=None):
        self.attributes = attributes
        self.target_class = target_class

        # cached results: coverage (X, fingerprint, mask), weight (fingerprint, weight)
        self.covers_cache = None
        self.weight_cache = None

        if lower is not None:
            self.lower = lower
            self.upper = upper
            self.flags = flags
            self.nominal_columns = nominal_columns
            return

        # lists created at their final length – one allocation instead of appending element by element
        n_columns = len(attributes)
        self.lower = [None] * n_columns
        self.upper = [None] * n_columns
        self.flags = [None] * n_columns
        self.nominal_columns = []
        for i in range(n_columns):
            attribute = attributes[i]
            if attribute.is_numeric():
                self.lower[i] = 0
                self.upper[i] = len(attribute.thresholds) - 1
            else:
                self.flags[i] = [True] * len(attribute.values)
                self.nominal_columns.append(i)

    def numeric_bounds(self, i):
        """Threshold values (lower, upper) of numeric column i."""
        thresholds = self.attributes[i].thresholds
        return thresholds[self.lower[i]], thresholds[self.upper[i]]

    def has_lower_bound(self, i):
        """True if the lower threshold of column i is finite."""
        return self.lower[i] > 0

    def has_upper_bound(self, i):
        """True if the upper threshold of column i is finite."""
        return self.upper[i] < len(self.attributes[i].thresholds) - 1

    def has_test(self, i):
        """True if the rule has any condition on column i.

        Thresholds are checked directly (no helper calls) – the function is called millions of times.
        """
        thresholds = self.attributes[i].thresholds
        if thresholds is not None:
            return self.lower[i] > 0 or self.upper[i] < len(thresholds) - 1
        return False in self.flags[i]

    def covers_example(self, example):
        """True if the example satisfies all tests of the rule."""
        for i in range(len(example)):
            value = example[i]

            if math.isnan(value):
                continue

            if self.attributes[i].is_numeric():
                low, high = self.numeric_bounds(i)
                if not (low < value < high):
                    return False
            else:
                if not self.flags[i][int(value)]:
                    return False

        return True

    def fingerprint(self):
        """Rule fingerprint: a copy of the thresholds and of the nominal-column flags, as tuples."""
        flags = []
        for i in self.nominal_columns:
            flags.append(tuple(self.flags[i]))
        return tuple(self.lower), tuple(self.upper), tuple(flags)

    def covers(self, X):
        """Coverage of X; from the cache if X and the fingerprint are unchanged. The mask is read-only."""
        key = self.fingerprint()
        if self.covers_cache is not None:
            cached_X, cached_key, cached_mask = self.covers_cache
            if cached_X is X and cached_key == key:
                return cached_mask

        mask = self.compute_covers(X)
        mask.flags.writeable = False
        self.covers_cache = (X, key, mask)
        return mask

    def compute_covers(self, X):
        """Coverage of all rows of X at once (vectorised, numpy); returns a True/False array."""
        covered = np.ones(len(X), dtype=bool)
        missing_all, column_has_missing = missing_values(X)

        for i in range(len(self.attributes)):
            if not self.has_test(i):
                continue

            column = X[:, i]
            missing = missing_all[:, i]

            if self.attributes[i].is_numeric():
                low, high = self.numeric_bounds(i)
                # in-place operations (&=, |=) – fewer temporary arrays
                passes = column > low
                passes &= column < high
            else:
                flags = np.array(self.flags[i])
                # NaN replaced by any code – it is overridden anyway by `passes |= missing`
                codes = np.where(missing, 0, column).astype(int)
                passes = flags[codes]

            # a missing value does not block coverage
            if column_has_missing[i]:
                passes |= missing
            covered &= passes

        return covered

    def complexity_weight(self):
        """Complexity weight; from the cache if the rule fingerprint is unchanged."""
        key = self.fingerprint()
        if self.weight_cache is not None and self.weight_cache[0] == key:
            return self.weight_cache[1]

        weight = self.compute_complexity_weight()
        self.weight_cache = (key, weight)
        return weight

    def compute_complexity_weight(self):
        """Sum of test weights (one-sided 0.5, interval 1, nominal 1) – contribution to L(RS), Eq. 3.3."""
        total = 0
        for i in range(len(self.attributes)):
            if not self.has_test(i):
                continue

            if not self.attributes[i].is_numeric():
                total += NOMINAL_TEST_WEIGHT
            elif self.has_lower_bound(i) and self.has_upper_bound(i):
                total += TWO_SIDED_TEST_WEIGHT
            else:
                total += ONE_SIDED_TEST_WEIGHT
        return total

    def copy(self):
        """Independent copy of thresholds and flags; column descriptions (immutable) are shared.

        Much faster than copy.deepcopy, which would also copy the column descriptions.
        The copied lists are passed to Rule(...), so __init__ does not build default lists.
        """
        copied_flags = list(self.flags)
        for i in self.nominal_columns:
            copied_flags[i] = list(self.flags[i])
        new_rule = Rule(self.attributes, self.target_class, list(self.lower), list(self.upper), copied_flags,
                        self.nominal_columns)
        # same thresholds and flags -> the cached results of the original are valid for the copy too
        new_rule.covers_cache = self.covers_cache
        new_rule.weight_cache = self.weight_cache
        return new_rule

    def describe(self):
        """Text form, e.g. "duration < 18 ∧ purpose = radio/tv → good"."""
        conditions = []
        for i in range(len(self.attributes)):
            if not self.has_test(i):
                continue
            attribute = self.attributes[i]

            if not attribute.is_numeric():
                allowed = []
                for number in range(len(attribute.values)):
                    if self.flags[i][number]:
                        allowed.append(str(attribute.values[number]))
                conditions.append(attribute.name + " = " + " ∨ ".join(allowed))
            else:
                low, high = self.numeric_bounds(i)
                if not self.has_upper_bound(i):
                    conditions.append(f"{attribute.name} > {low:g}")
                elif not self.has_lower_bound(i):
                    conditions.append(f"{attribute.name} < {high:g}")
                else:
                    conditions.append(f"{low:g} < {attribute.name} < {high:g}")

        if not conditions:
            return f"(always true) → {self.target_class}"
        return " ∧ ".join(conditions) + f" → {self.target_class}"


def create_rule_around_example(example, attributes, target_class):
    """The narrowest rule covering the given example (population initialisation)."""
    rule = Rule(attributes, target_class)

    for i in range(len(example)):
        value = example[i]
        if math.isnan(value):
            continue

        attribute = attributes[i]
        if attribute.is_numeric():
            for number in range(len(attribute.thresholds)):
                if attribute.thresholds[number] < value:
                    rule.lower[i] = number
                elif attribute.thresholds[number] > value:
                    rule.upper[i] = number
                    break
        else:
            rule.flags[i] = [False] * len(attribute.values)
            rule.flags[i][int(value)] = True

    return rule
