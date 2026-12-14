"""EDRL-MD evolutionary operators.

The operators change the individual in place and draw random numbers only from the given random_generator.
"""

import math

import numpy as np

from edrl_md.rule import create_rule_around_example


def insert_positive(rule_set, X, is_positive, attributes, max_rules, random_generator):
    """Makes the rule set cover a randomly drawn, so far uncovered positive example.

    At random: a new rule around the example (when there are fewer than max_rules rules) or widening
    of a random existing rule.
    """
    covered = rule_set.covers(X)
    uncovered_positive_numbers = np.flatnonzero(is_positive & ~covered)

    if len(uncovered_positive_numbers) == 0:
        return

    example = X[random_generator.choice(uncovered_positive_numbers)]

    can_add_rule = len(rule_set.rules) < max_rules
    if can_add_rule and random_generator.rand() < 0.5:
        new_rule = create_rule_around_example(example, attributes, rule_set.target_class)
        rule_set.rules.append(new_rule)
    else:
        rule_number = random_generator.randint(len(rule_set.rules))
        widen_rule_to_cover(rule_set.rules[rule_number], example)


def widen_rule_to_cover(rule, example):
    """Widens every test of the rule that the example does not satisfy."""
    for i in range(len(example)):
        value = example[i]
        if math.isnan(value):
            continue

        attribute = rule.attributes[i]
        if not attribute.is_numeric():
            rule.flags[i][int(value)] = True
            continue

        low, high = rule.numeric_bounds(i)
        if value >= high:
            for number in range(len(attribute.thresholds)):
                if attribute.thresholds[number] > value:
                    rule.upper[i] = number
                    break
        elif value <= low:
            for number in range(len(attribute.thresholds)):
                if attribute.thresholds[number] < value:
                    rule.lower[i] = number


def remove_negative(rule_set, X, is_positive, random_generator):
    """Makes the rule set stop covering a randomly drawn covered negative example."""
    covered = rule_set.covers(X)
    covered_negative_numbers = np.flatnonzero(covered & ~is_positive)

    if len(covered_negative_numbers) == 0:
        return

    example = X[random_generator.choice(covered_negative_numbers)]

    for rule in rule_set.rules:
        if rule.covers_example(example):
            narrow_rule_to_exclude(rule, example, random_generator)


def narrow_rule_to_exclude(rule, example, random_generator):
    """Narrows one random test of the rule so that the example is excluded."""
    candidate_columns = np.flatnonzero(~np.isnan(example))

    if len(candidate_columns) == 0:
        return

    i = random_generator.choice(candidate_columns)
    value = example[i]
    attribute = rule.attributes[i]

    if not attribute.is_numeric():
        rule.flags[i][int(value)] = False
    elif random_generator.rand() < 0.5:
        for number in range(len(attribute.thresholds)):
            if attribute.thresholds[number] > value:
                rule.lower[i] = number
                break
    else:
        for number in range(len(attribute.thresholds)):
            if attribute.thresholds[number] < value:
                rule.upper[i] = number


def drop_string(rule_set, random_generator):
    """Removes a random rule (only when the set has at least two)."""
    if len(rule_set.rules) < 2:
        return


    number = random_generator.randint(len(rule_set.rules))
    rule_set.rules.pop(number)


def crossover(rule_set_1, rule_set_2, random_generator):
    """Crossover: random rules of two rule sets exchange whole segments (tests), each with p = 0.5."""
    rule_number_1 = random_generator.randint(len(rule_set_1.rules))
    rule_number_2 = random_generator.randint(len(rule_set_2.rules))
    rule_1 = rule_set_1.rules[rule_number_1]
    rule_2 = rule_set_2.rules[rule_number_2]

    for i in range(len(rule_1.attributes)):
        if random_generator.rand() < 0.5:
            swap_segment(rule_1, rule_2, i)


def swap_segment(rule_1, rule_2, i):
    """Swaps the test of column i between the rules."""
    lower_1 = rule_1.lower[i]
    upper_1 = rule_1.upper[i]
    flags_1 = rule_1.flags[i]

    rule_1.lower[i] = rule_2.lower[i]
    rule_1.upper[i] = rule_2.upper[i]
    rule_1.flags[i] = rule_2.flags[i]

    rule_2.lower[i] = lower_1
    rule_2.upper[i] = upper_1
    rule_2.flags[i] = flags_1


def mutate(rule_set, p_mutation, random_generator):
    """Each segment of each rule mutates with probability p_mutation."""
    for rule in rule_set.rules:
        for i in range(len(rule.attributes)):
            if random_generator.rand() < p_mutation:
                mutate_segment(rule, i, random_generator)


def mutate_segment(rule, i, random_generator):
    """Mutation of one segment: no test -> a new test; a test -> removal or modification."""
    if not rule.has_test(i):
        create_random_test(rule, i, random_generator)
    elif random_generator.rand() < 0.5:
        remove_test(rule, i)
    else:
        change_test(rule, i, random_generator)


def create_random_test(rule, i, random_generator):
    """A new random test on a column that had none."""
    attribute = rule.attributes[i]

    if not attribute.is_numeric():
        rule.flags[i] = (random_generator.rand(len(attribute.values)) < 0.5).tolist()
        return

    numbers = random_generator.choice(len(attribute.thresholds), size=2, replace=False)
    rule.lower[i] = int(min(numbers))
    rule.upper[i] = int(max(numbers))


def remove_test(rule, i):
    """Removes the test from column i."""
    attribute = rule.attributes[i]
    if attribute.is_numeric():
        rule.lower[i] = 0
        rule.upper[i] = len(attribute.thresholds) - 1
    else:
        rule.flags[i] = [True] * len(attribute.values)


def change_test(rule, i, random_generator):
    """Modifies an existing test (a threshold of a numeric column or a flag of a nominal one)."""
    attribute = rule.attributes[i]

    if not attribute.is_numeric():
        number = random_generator.randint(len(attribute.values))
        rule.flags[i][number] = not rule.flags[i][number]
    elif random_generator.rand() < 0.5:
        change_lower_threshold(rule, i, random_generator)
    else:
        change_upper_threshold(rule, i, random_generator)


def change_lower_threshold(rule, i, random_generator):
    """New lower-threshold number (Eq. 3.5)."""
    a = rule.lower[i]
    b = rule.upper[i]
    r = random_generator.rand()

    if random_generator.rand() < 0.5:
        rule.lower[i] = a - mutation_step(r, a)
    else:
        rule.lower[i] = a + mutation_step(r, b - a - 1)


def change_upper_threshold(rule, i, random_generator):
    """New upper-threshold number (Eq. 3.7)."""
    a = rule.lower[i]
    b = rule.upper[i]
    last = len(rule.attributes[i].thresholds) - 1
    r = random_generator.rand()

    if random_generator.rand() < 0.5:
        rule.upper[i] = b - mutation_step(r, b - a - 1)
    else:
        rule.upper[i] = b + mutation_step(r, last - b)


def mutation_step(r, distance):
    """Threshold shift Δ(r, d) = ⌈d·(1 − r^0.3)⌉ (Eq. 3.6); small shifts are more frequent."""
    if distance <= 0:
        return 0
    return math.ceil(distance * (1 - r ** 0.3))
