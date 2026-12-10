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

last_missing = None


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


def missing_values(X):
    """Braki danych (NaN) tabeli X: (maska braków, czy kolumna ma braki); liczone raz dla danego obiektu X."""
    global last_missing
    if last_missing is not None and last_missing[0] is X:
        return last_missing[1], last_missing[2]

    missing = np.isnan(X)
    column_has_missing = missing.any(axis=0)
    last_missing = (X, missing, column_has_missing)
    return missing, column_has_missing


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
    lower, upper, flags, nominal_columns podaje tylko copy(); bez nich reguła startuje bez testów.
    nominal_columns – numery kolumn nominalnych; tylko one mają flagi (w liczbowych flags[i] = None).

    Pokrycie i waga złożoności są zapamiętywane z odciskiem reguły (fingerprint); zmiana progów
    lub flag zmienia odcisk, więc operatory nie muszą niczego kasować.
    """

    def __init__(self, attributes, target_class, lower=None, upper=None, flags=None, nominal_columns=None):
        self.attributes = attributes
        self.target_class = target_class

        # zapamiętane wyniki: pokrycie (X, odcisk, maska), waga (odcisk, waga)
        self.covers_cache = None
        self.weight_cache = None

        if lower is not None:
            self.lower = lower
            self.upper = upper
            self.flags = flags
            self.nominal_columns = nominal_columns
            return

        # listy od razu w docelowej długości – jedna alokacja zamiast append po elemencie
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
        """True, jeśli reguła ma jakikolwiek warunek na kolumnie i.

        Progi sprawdzane wprost (bez wywołań pomocniczych) – funkcja jest wołana miliony razy.
        """
        thresholds = self.attributes[i].thresholds
        if thresholds is not None:
            return self.lower[i] > 0 or self.upper[i] < len(thresholds) - 1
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

    def fingerprint(self):
        """Odcisk reguły: kopia progów i flag kolumn nominalnych jako krotki."""
        flags = []
        for i in self.nominal_columns:
            flags.append(tuple(self.flags[i]))
        return tuple(self.lower), tuple(self.upper), tuple(flags)

    def covers(self, X):
        """Pokrycie X; z pamięci, jeśli X i odcisk się nie zmieniły. Maska tylko do odczytu."""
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
        """Pokrycie wszystkich wierszy X naraz (wektorowo, numpy); zwraca tablicę True/False."""
        covered = np.ones(len(X), dtype=bool)
        missing_all, column_has_missing = missing_values(X)

        for i in range(len(self.attributes)):
            if not self.has_test(i):
                continue

            column = X[:, i]
            missing = missing_all[:, i]

            if self.attributes[i].is_numeric():
                low, high = self.numeric_bounds(i)
                # operacje w miejscu (&=, |=) – mniej tymczasowych tablic
                passes = column > low
                passes &= column < high
            else:
                flags = np.array(self.flags[i])
                # NaN zastępujemy dowolnym kodem – i tak pomijamy go w `passes |= missing`
                codes = np.where(missing, 0, column).astype(int)
                passes = flags[codes]

            # brak wartości nie blokuje pokrycia
            if column_has_missing[i]:
                passes |= missing
            covered &= passes

        return covered

    def complexity_weight(self):
        """Waga złożoności; z pamięci, jeśli odcisk reguły się nie zmienił."""
        key = self.fingerprint()
        if self.weight_cache is not None and self.weight_cache[0] == key:
            return self.weight_cache[1]

        weight = self.compute_complexity_weight()
        self.weight_cache = (key, weight)
        return weight

    def compute_complexity_weight(self):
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
        Gotowe kopie list trafiają do Rule(...), więc __init__ nie buduje list domyślnych.
        """
        copied_flags = list(self.flags)
        for i in self.nominal_columns:
            copied_flags[i] = list(self.flags[i])
        new_rule = Rule(self.attributes, self.target_class, list(self.lower), list(self.upper), copied_flags,
                        self.nominal_columns)
        # te same progi i flagi -> zapamiętane wyniki oryginału są poprawne także dla kopii
        new_rule.covers_cache = self.covers_cache
        new_rule.weight_cache = self.weight_cache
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
