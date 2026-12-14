"""Tests of the EDRL-MD operators."""

from deap import creator
from sklearn.utils import check_random_state

from conftest import make_rule
import edrl_md.evolution  # noqa: F401 – creates the classes creator.Individual and creator.FitnessMax
from edrl_md.operators import crossover, drop_string, insert_positive, mutate, mutation_step, remove_negative
from edrl_md.rule import Rule
from edrl_md.rule_set import count_covered


def test_mutation_step_formula():
    # Δ(r, d) = ⌈d · (1 − r^0.3)⌉
    assert mutation_step(0.0, 10) == 10
    assert mutation_step(1.0, 10) == 0
    assert mutation_step(0.5, 2) == 1
    assert mutation_step(0.3, 0) == 0


def test_drop_string_needs_two_rules(example):
    generator = check_random_state(1)
    one = creator.Individual([make_rule(example["attributes"], upper=1)], "good")
    drop_string(one, generator)
    assert len(one.rules) == 1
    two = creator.Individual([make_rule(example["attributes"], upper=1),
                              make_rule(example["attributes"], purpose=["education"])], "good")
    drop_string(two, generator)
    assert len(two.rules) == 1


def test_mutation_with_zero_probability_changes_nothing(example):
    individual = creator.Individual([make_rule(example["attributes"], lower=1, upper=2)], "good")
    mutate(individual, 0.0, check_random_state(1))
    assert (individual.rules[0].lower, individual.rules[0].upper) == ([1, None], [2, None])


def test_crossover_keeps_number_of_rules(example):
    attributes = example["attributes"]
    first = creator.Individual([make_rule(attributes, upper=1)], "good")
    second = creator.Individual([make_rule(attributes, purpose=["education"]),
                                 make_rule(attributes, lower=2)], "good")
    crossover(first, second, check_random_state(1))
    assert (len(first.rules), len(second.rules)) == (1, 2)


def test_insert_positive_respects_max_rules(example):
    individual = creator.Individual([make_rule(example["attributes"], upper=1)], "good")
    before, _ = count_covered(individual, example["X"], example["is_positive"])
    insert_positive(individual, example["X"], example["is_positive"], example["attributes"],
                    max_rules=1, random_generator=check_random_state(1))
    after, _ = count_covered(individual, example["X"], example["is_positive"])
    assert len(individual.rules) == 1
    assert after > before


def test_remove_negative_reduces_negatives(example):
    individual = creator.Individual([Rule(example["attributes"], "good")], "good")  # covers everyone
    remove_negative(individual, example["X"], example["is_positive"], check_random_state(1))
    _, negative = count_covered(individual, example["X"], example["is_positive"])
    assert negative < 2
