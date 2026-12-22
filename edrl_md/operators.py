"""EDRL-MD operators on the population in arrays (evolution.py): pp. 66–73, Alg. 3.1.

Each operator changes individual k of the population in place (evolution.py then evaluates all of them).
  - one rule (individual k, rule r): counterparts of the Rule methods – clear_rule, has_test,
    covers_example, rule_around_example (p. 65), widen_rule, narrow_rule, copy_rule,
  - operators: InsertPositive, RemoveNegative (pp. 66–68), DropString (p. 68), crossover (pp. 68–69),
    mutation with step Δ(r, d) (pp. 70–73). InsertPositive and RemoveNegative take the example e+ / e−
    drawn at evaluation (evolution.py, draw_example – dissertation 5.5.2).
@njit functions are compiled by Numba; random numbers come from the Numba generator (np.random).
inline="always" – Numba pastes the function body at the call site: passing a dozen population arrays
at every call cost about 1/3 of the operator time.
"""

import math

import numpy as np
from numba import njit


@njit(inline="always")
def clear_rule(population, data_arrays, k, r):
    """Rule without tests: thresholds −inf and +inf, all nominal values allowed (as Rule(...))."""
    for i in range(len(data_arrays.is_numeric)):
        population.lower[k, r, i] = 0
        population.upper[k, r, i] = max(data_arrays.n_thresholds[i] - 1, 0)
    population.flags[k, r, :] = 1


@njit(inline="always")
def has_test(population, data_arrays, k, r, i):
    """Whether the rule has a test on column i (as Rule.has_test)."""
    if data_arrays.is_numeric[i]:
        return population.lower[k, r, i] > 0 or population.upper[k, r, i] < data_arrays.n_thresholds[i] - 1
    start = data_arrays.value_offset[i]
    for v in range(data_arrays.n_values[i]):
        if population.flags[k, r, start + v] == 0:
            return True
    return False


@njit(inline="always")
def covers_example(population, data_arrays, k, r, example):
    """Whether the rule covers the example (as Rule.covers_example); a missing value satisfies the test (p. 78)."""
    for i in range(len(example)):
        value = example[i]
        if math.isnan(value):
            continue
        if data_arrays.is_numeric[i]:
            low = data_arrays.thresholds[i, population.lower[k, r, i]]
            high = data_arrays.thresholds[i, population.upper[k, r, i]]
            if not (low < value < high):
                return False
        elif population.flags[k, r, data_arrays.value_offset[i] + int(value)] == 0:
            return False
    return True


@njit(inline="always")
def rule_around_example(population, data_arrays, k, r, example):
    """Rule around an example (pp. 65–66; as create_rule_around_example)."""
    clear_rule(population, data_arrays, k, r)
    for i in range(len(example)):
        value = example[i]
        if math.isnan(value):
            continue
        if data_arrays.is_numeric[i]:
            for number in range(data_arrays.n_thresholds[i]):
                if data_arrays.thresholds[i, number] < value:
                    population.lower[k, r, i] = number
                elif data_arrays.thresholds[i, number] > value:
                    population.upper[k, r, i] = number
                    break
        else:
            start = data_arrays.value_offset[i]
            population.flags[k, r, start:start + data_arrays.n_values[i]] = 0
            population.flags[k, r, start + int(value)] = 1


@njit(inline="always")
def widen_rule(population, data_arrays, k, r, example):
    """Widening of the rule so that it covers the example (p. 70; as widen_rule_to_cover)."""
    for i in range(len(example)):
        value = example[i]
        if math.isnan(value):
            continue
        if not data_arrays.is_numeric[i]:
            population.flags[k, r, data_arrays.value_offset[i] + int(value)] = 1
            continue
        low = data_arrays.thresholds[i, population.lower[k, r, i]]
        high = data_arrays.thresholds[i, population.upper[k, r, i]]
        if value >= high:
            for number in range(data_arrays.n_thresholds[i]):   # first threshold above the value
                if data_arrays.thresholds[i, number] > value:
                    population.upper[k, r, i] = number
                    break
        elif value <= low:
            for number in range(data_arrays.n_thresholds[i]):   # last (largest) threshold below the value
                if data_arrays.thresholds[i, number] < value:
                    population.lower[k, r, i] = number


@njit(inline="always")
def narrow_rule(population, data_arrays, k, r, example):
    """Narrowing of the rule so that it no longer covers the example (pp. 71–72; as narrow_rule_to_exclude)."""
    n_known = 0
    for i in range(len(example)):
        if not math.isnan(example[i]):
            n_known += 1
    if n_known == 0:
        return
    chosen = np.random.randint(0, n_known)   # random column with a known value
    i = -1
    for column in range(len(example)):
        if not math.isnan(example[column]):
            chosen -= 1
            if chosen < 0:
                i = column
                break
    value = example[i]
    if not data_arrays.is_numeric[i]:
        population.flags[k, r, data_arrays.value_offset[i] + int(value)] = 0
    elif np.random.random() < 0.5:
        for number in range(data_arrays.n_thresholds[i]):   # lower = first threshold above the value
            if data_arrays.thresholds[i, number] > value:
                population.lower[k, r, i] = number
                break
    else:
        for number in range(data_arrays.n_thresholds[i]):   # upper = last threshold below the value
            if data_arrays.thresholds[i, number] < value:
                population.upper[k, r, i] = number


@njit(inline="always")
def copy_rule(population, k, source_rule, target_rule):
    """Copy of a rule within individual k (used when a rule is removed)."""
    population.lower[k, target_rule, :] = population.lower[k, source_rule, :]
    population.upper[k, target_rule, :] = population.upper[k, source_rule, :]
    population.flags[k, target_rule, :] = population.flags[k, source_rule, :]


@njit(inline="always")
def insert_positive(population, data_arrays, k, max_rules):
    """InsertPositive (pp. 69–70): uncovered positive e+ drawn at evaluation (e_plus, 5.5.2);
    a new rule or a widening."""
    number = population.e_plus[k]
    if number < 0:
        return
    example = data_arrays.X[number]
    if population.n_rules[k] < max_rules and np.random.random() < 0.5:
        rule_around_example(population, data_arrays, k, population.n_rules[k], example)
        population.n_rules[k] += 1
    else:
        widen_rule(population, data_arrays, k, np.random.randint(0, population.n_rules[k]), example)


@njit(inline="always")
def remove_negative(population, data_arrays, k):
    """RemoveNegative (pp. 71–73): covered negative e− drawn at evaluation (e_minus, 5.5.2);
    narrowing of every rule that covers it."""
    number = population.e_minus[k]
    if number < 0:
        return
    example = data_arrays.X[number]
    for r in range(population.n_rules[k]):
        if covers_example(population, data_arrays, k, r, example):
            narrow_rule(population, data_arrays, k, r, example)


@njit(inline="always")
def drop_string(population, k):
    """DropString: removal of a random rule (only when the individual has at least 2)."""
    n = population.n_rules[k]
    if n < 2:
        return
    removed = np.random.randint(0, n)
    for r in range(removed, n - 1):   # the rules after the removed one move one place left
        copy_rule(population, k, r + 1, r)
    population.n_rules[k] = n - 1


@njit(inline="always")
def crossover(population, data_arrays, k1, k2):
    """Crossover (pp. 66–67): a random rule of each individual, each segment swapped with p = 0.5."""
    r1 = np.random.randint(0, population.n_rules[k1])
    r2 = np.random.randint(0, population.n_rules[k2])
    for i in range(len(data_arrays.is_numeric)):
        if np.random.random() < 0.5:
            if data_arrays.is_numeric[i]:
                population.lower[k1, r1, i], population.lower[k2, r2, i] = population.lower[k2, r2, i], population.lower[k1, r1, i]
                population.upper[k1, r1, i], population.upper[k2, r2, i] = population.upper[k2, r2, i], population.upper[k1, r1, i]
            else:
                start = data_arrays.value_offset[i]
                for v in range(start, start + data_arrays.n_values[i]):
                    population.flags[k1, r1, v], population.flags[k2, r2, v] = population.flags[k2, r2, v], population.flags[k1, r1, v]


@njit(inline="always")
def mutation_step(r, distance):
    """Δ(r, d) = ⌈d · (1 − r^0.3)⌉ (p. 68)."""
    if distance <= 0:
        return 0
    return int(math.ceil(distance * (1 - r ** 0.3)))


@njit(inline="always")
def mutate_segment(population, data_arrays, k, r, i):
    """Mutation of one segment (pp. 67–68; as mutate_segment): no test -> a random test,
    a test -> removal (p = 0.5) or a change."""
    if not has_test(population, data_arrays, k, r, i):
        if data_arrays.is_numeric[i]:   # random test: two different threshold numbers, the smaller is the lower
            a = np.random.randint(0, data_arrays.n_thresholds[i])
            b = np.random.randint(0, data_arrays.n_thresholds[i] - 1)
            if b >= a:
                b += 1
            population.lower[k, r, i] = min(a, b)
            population.upper[k, r, i] = max(a, b)
        else:
            start = data_arrays.value_offset[i]
            for v in range(start, start + data_arrays.n_values[i]):
                population.flags[k, r, v] = 1 if np.random.random() < 0.5 else 0
    elif np.random.random() < 0.5:   # removal of the test
        if data_arrays.is_numeric[i]:
            population.lower[k, r, i] = 0
            population.upper[k, r, i] = data_arrays.n_thresholds[i] - 1
        else:
            start = data_arrays.value_offset[i]
            population.flags[k, r, start:start + data_arrays.n_values[i]] = 1
    elif not data_arrays.is_numeric[i]:   # change of a nominal test: one flag flipped
        v = data_arrays.value_offset[i] + np.random.randint(0, data_arrays.n_values[i])
        population.flags[k, r, v] = 1 - population.flags[k, r, v]
    else:                             # change of a numeric test: lower or upper threshold
        a = population.lower[k, r, i]
        b = population.upper[k, r, i]
        if np.random.random() < 0.5:
            step_r = np.random.random()
            if np.random.random() < 0.5:
                population.lower[k, r, i] = a - mutation_step(step_r, a)
            else:
                population.lower[k, r, i] = a + mutation_step(step_r, b - a - 1)
        else:
            step_r = np.random.random()
            if np.random.random() < 0.5:
                population.upper[k, r, i] = b - mutation_step(step_r, b - a - 1)
            else:
                population.upper[k, r, i] = b + mutation_step(step_r, data_arrays.n_thresholds[i] - 1 - b)


@njit(inline="always")
def mutate(population, data_arrays, k, p_mutation):
    """Mutation: each segment of each rule changes with probability p_mutation."""
    for r in range(population.n_rules[k]):
        for i in range(len(data_arrays.is_numeric)):
            if np.random.random() < p_mutation:
                mutate_segment(population, data_arrays, k, r, i)
