"""Reguła decyzyjna EDRL-MD i opis kolumn danych.

Test na kolumnie liczbowej to przedział między dwoma progami granicznymi (zapisany jako
numery progów na liście), a na kolumnie nominalnej – zbiór dozwolonych wartości
(lista flag True/False). Brak wartości w przykładzie nie blokuje pokrycia.
"""

import math
import numpy as np

TWO_SIDED_TEST_WEIGHT = 1
ONE_SIDED_TEST_WEIGHT = 0.5
NOMINAL_TEST_WEIGHT = 1


def compute_boundary_thresholds(values, is_positive):
    """Progi graniczne kolumny liczbowej: środki między kolejnymi wartościami, przy których zmienia się klasa.

    Zwraca listę od -inf do +inf, np. duration [6, 48, 12, 24, 60] z klasami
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


class Attribute:
    """Opis kolumny: nazwa i progi (kolumna liczbowa) albo lista wartości (nominalna)."""

    def __init__(self, name, thresholds=None, values=None):
        self.name = name
        self.thresholds = thresholds
        self.values = values

    def is_numeric(self):
        """True dla kolumny liczbowej."""
        return self.thresholds is not None


def build_attributes(X, names, nominal_values, is_positive):
    """Opisy wszystkich kolumn; progi liczone względem klasy pozytywnej."""
    attributes = []
    for i in range(len(names)):
        if nominal_values[i] is None:
            thresholds = compute_boundary_thresholds(X[:, i].tolist(), is_positive)
            attributes.append(Attribute(names[i], thresholds=thresholds))
        else:
            attributes.append(Attribute(names[i], values=nominal_values[i]))
    return attributes


class Rule:
    """Reguła: koniunkcja testów na kolumnach i klasa, którą wskazuje.

    Kolumna liczbowa i: test lower[i] < x < upper[i] (numery progów; 0 i ostatni = brak ograniczenia).
    Kolumna nominalna i: flags[i] – które wartości są dozwolone (same True = brak testu).
    """

    def __init__(self, attributes, target_class):
        self.attributes = attributes
        self.target_class = target_class

        self.lower = []
        self.upper = []
        self.flags = []

        for attribute in attributes:
            if attribute.is_numeric():
                self.lower.append(0)
                self.upper.append(len(attribute.thresholds) - 1)
                self.flags.append(None)
            else:
                self.lower.append(None)
                self.upper.append(None)
                self.flags.append([True] * len(attribute.values))

    def numeric_bounds(self, i):
        """Wartości progów (dolny, górny) kolumny liczbowej i."""
        thresholds = self.attributes[i].thresholds
        return thresholds[self.lower[i]], thresholds[self.upper[i]]

    def has_lower_bound(self, i):
        """True, jeśli dolny próg kolumny i jest skończony."""
        return self.lower[i] > 0

    def has_upper_bound(self, i):
        """True, jeśli górny próg kolumny i jest skończony."""
        return self.upper[i] < len(self.attributes[i].thresholds) - 1

    def has_test(self, i):
        """True, jeśli reguła ma jakikolwiek warunek na kolumnie i."""
        if self.attributes[i].is_numeric():
            return self.has_lower_bound(i) or self.has_upper_bound(i)
        return False in self.flags[i]

    def covers_example(self, example):
        """True, jeśli przykład spełnia wszystkie testy reguły."""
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

    def covers(self, X):
        """Pokrycie wszystkich wierszy X naraz (wektorowo, numpy); zwraca tablicę True/False."""
        covered = np.ones(len(X), dtype=bool)

        for i in range(len(self.attributes)):
            if not self.has_test(i):
                continue

            column = X[:, i]
            missing = np.isnan(column)

            if self.attributes[i].is_numeric():
                low, high = self.numeric_bounds(i)
                passes = (column > low) & (column < high)
            else:
                flags = np.array(self.flags[i])
                # NaN zastępujemy dowolnym kodem – i tak pomijamy go w `passes | missing`
                codes = np.where(missing, 0, column).astype(int)
                passes = flags[codes]

            # brak wartości nie blokuje pokrycia
            covered &= passes | missing

        return covered

    def complexity_weight(self):
        """Suma wag testów (jednostronny 0.5, przedział 1, nominalny 1) – wkład do L(RS), wzór 3.3."""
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
        """Niezależna kopia progów i flag; opisy kolumn (niezmienne) są współdzielone.

        Znacznie szybsze niż copy.deepcopy, które kopiowałoby też opisy kolumn.
        """
        new_rule = Rule(self.attributes, self.target_class)

        new_rule.lower = list(self.lower)
        new_rule.upper = list(self.upper)

        new_rule.flags = []
        for flags in self.flags:
            if flags is None:
                new_rule.flags.append(None)
            else:
                new_rule.flags.append(list(flags))
        return new_rule

    def describe(self):
        """Zapis tekstowy, np. „duration < 18 ∧ purpose = radio/tv → good”."""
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
            return f"(zawsze prawda) → {self.target_class}"
        return " ∧ ".join(conditions) + f" → {self.target_class}"


def create_rule_around_example(example, attributes, target_class):
    """Najwęższa reguła pokrywająca dany przykład (inicjalizacja populacji)."""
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
