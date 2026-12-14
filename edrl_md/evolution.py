"""EDRL-MD evolution for one class (Alg. 3.1).

Generation: selection (linear scaling + roulette) -> recombination -> evaluation -> elitist model.
Stop: no improvement of the best fitness for N_TERM generations.
"""

from dataclasses import dataclass

import numpy as np
from deap import base, creator, tools

from edrl_md.operators import crossover, drop_string, insert_positive, mutate, remove_negative
from edrl_md.rule import create_rule_around_example
from edrl_md.rule_set import RuleSet, fitness


# One criterion, maximised.
creator.create("FitnessMax", base.Fitness, weights=(1.0,))

# Individual = RuleSet with a fitness field.
creator.create("Individual", RuleSet, fitness=creator.FitnessMax)

toolbox = base.Toolbox()


def clone_individual(individual):
    """Fast copy of an individual (Rule.copy instead of deepcopy) together with its fitness."""
    copied_rules = []
    for rule in individual.rules:
        copied_rules.append(rule.copy())
    copy = creator.Individual(copied_rules, individual.target_class)
    if individual.fitness.valid:
        copy.fitness.values = individual.fitness.values
    return copy


toolbox.register("clone", clone_individual)


@dataclass
class EvolutionData:
    """Data of one evolution: X, positive-class mask, column descriptions and the class."""

    X: object
    is_positive: object
    attributes: list
    target_class: object


def create_initial_population(data, population_size, random_generator):
    """Initial population: each individual is one rule around a random positive example."""
    positive_numbers = np.flatnonzero(data.is_positive)

    population = []
    for i in range(population_size):
        number = random_generator.choice(positive_numbers)

        rule = create_rule_around_example(data.X[number], data.attributes, data.target_class)
        population.append(creator.Individual([rule], data.target_class))
    return population


def evaluate_population(population, X, is_positive, alpha):
    """Computes the fitness f of each individual and stores it in individual.fitness.values."""
    for individual in population:
        score = fitness(individual, X, is_positive, alpha)
        individual.fitness.values = (score,)


def get_scores(population):
    """Fitness values of the individuals, in population order."""
    scores = []
    for individual in population:
        scores.append(individual.fitness.values[0])
    return scores


def linear_scaling(scores, c_max):
    """Linear fitness scaling f' = a·f + b (Eqs. 2.4–2.7).

    Keeps the average and gives the best c_max times the average. If the worst value would
    become negative, scales less, so that the worst becomes 0 (Goldberg's variant).
    """
    average = sum(scores) / len(scores)
    best = max(scores)
    worst = min(scores)

    if best == average:
        return list(scores)

    # the formula divides by (c_max − 1); c_max = 1 means equal chances
    if c_max <= 1:
        return [average] * len(scores)

    lowest_allowed = (c_max * average - best) / (c_max - 1)

    # basic variant, when the worst value does not drop below zero
    if worst > lowest_allowed:
        a = (c_max - 1) * average / (best - average)
        b = average * (best - c_max * average) / (best - average)
    else:
        a = average / (average - worst)
        b = -worst * average / (average - worst)

    scaled = a * np.array(scores) + b
    # rounding may give e.g. −1e-17
    scaled = np.maximum(scaled, 0)
    return scaled.tolist()


def roulette_selection(population, scaled_scores, random_generator):
    """Roulette selection: draws copies of individuals with probability proportional to fitness."""
    total = sum(scaled_scores)

    if total > 0:
        probabilities = np.array(scaled_scores) / total
    else:
        probabilities = np.ones(len(scaled_scores)) / len(scaled_scores)

    numbers = random_generator.choice(len(population), size=len(population), p=probabilities)

    new_population = []
    for number in numbers:
        new_population.append(toolbox.clone(population[number]))
    return new_population


def apply_elitism(population, hall_of_fame, random_generator):
    """Elitist model: if the new population is worse than the best so far, puts a copy of it in a random place."""
    elite = hall_of_fame[0]
    elite_score = elite.fitness.values[0]

    if max(get_scores(population)) >= elite_score:
        return

    number = random_generator.randint(len(population))
    population[number] = toolbox.clone(elite)


def recombine(population, evolution_toolbox, settings, random_generator):
    """Operators of one generation in the order of Alg. 3.1: InsertPositive/RemoveNegative, DropString, mutation, crossover."""
    for individual in population:
        if random_generator.rand() < settings.p_insert_remove:
            if random_generator.rand() < 0.5:
                evolution_toolbox.insert_positive(individual)
            else:
                evolution_toolbox.remove_negative(individual)

        if random_generator.rand() < settings.p_drop:
            evolution_toolbox.drop_string(individual)

        evolution_toolbox.mutate(individual)

    pool = []
    for number in range(len(population)):
        if random_generator.rand() < settings.p_crossover:
            pool.append(number)

    pool = random_generator.permutation(pool)

    # consecutive pairs from the shuffled pool; an individual without a pair is not crossed
    for k in range(0, len(pool) - 1, 2):
        evolution_toolbox.crossover(population[pool[k]], population[pool[k + 1]])


def select(population, c_max, random_generator):
    """Linear scaling + roulette."""
    scaled_scores = linear_scaling(get_scores(population), c_max)
    return roulette_selection(population, scaled_scores, random_generator)


def create_toolbox(data, settings, random_generator):
    """DEAP toolbox of one evolution: operators, selection and evaluation with bound parameters."""
    evolution_toolbox = base.Toolbox()

    evolution_toolbox.register(
        "insert_positive", insert_positive, X=data.X, is_positive=data.is_positive,
        attributes=data.attributes, max_rules=settings.max_rules, random_generator=random_generator,
    )
    evolution_toolbox.register(
        "remove_negative", remove_negative, X=data.X, is_positive=data.is_positive,
        random_generator=random_generator,
    )
    evolution_toolbox.register("drop_string", drop_string, random_generator=random_generator)
    # None = 1/N: on average one mutation per rule
    p_mutation = settings.p_mutation
    if p_mutation is None:
        p_mutation = 1 / len(data.attributes)
    evolution_toolbox.register("mutate", mutate, p_mutation=p_mutation, random_generator=random_generator)
    evolution_toolbox.register("crossover", crossover, random_generator=random_generator)

    evolution_toolbox.register("select", select, c_max=settings.c_max, random_generator=random_generator)
    evolution_toolbox.register(
        "evaluate", evaluate_population, X=data.X, is_positive=data.is_positive, alpha=settings.alpha
    )
    return evolution_toolbox


def get_score(individual):
    """Fitness of an individual as a number (for tools.Statistics)."""
    return individual.fitness.values[0]


def create_statistics():
    """Generation statistics (best and average fitness) and an empty Logbook."""
    statistics = tools.Statistics(get_score)
    statistics.register("best", np.max)
    statistics.register("average", np.mean)

    logbook = tools.Logbook()
    logbook.header = ["generation", "best", "average"]
    return statistics, logbook


def record_generation(logbook, statistics, population, generation, verbose):
    """Appends the generation row to the logbook (and prints it when verbose)."""
    record = statistics.compile(population)
    logbook.record(generation=generation, best=record["best"], average=record["average"])
    if verbose:
        print(logbook.stream)


def next_generation(population, evolution_toolbox, hall_of_fame, settings, random_generator):
    """One generation; returns the new, evaluated population."""
    population = evolution_toolbox.select(population)

    recombine(population, evolution_toolbox, settings, random_generator)
    evolution_toolbox.evaluate(population)

    # before updating HallOfFame – hall_of_fame[0] is still the best of the previous generations
    apply_elitism(population, hall_of_fame, random_generator)
    hall_of_fame.update(population)
    return population


def evolve_rule_set(data, settings, random_generator, verbose=False):
    """The whole evolution for one class; returns (best individual, logbook)."""
    evolution_toolbox = create_toolbox(data, settings, random_generator)

    population = create_initial_population(data, settings.population_size, random_generator)
    evolution_toolbox.evaluate(population)
    hall_of_fame = tools.HallOfFame(1)
    hall_of_fame.update(population)

    statistics, logbook = create_statistics()
    record_generation(logbook, statistics, population, 0, verbose)

    best_score = get_score(hall_of_fame[0])
    generations_without_improvement = 0
    generation = 0

    while generations_without_improvement < settings.n_term:
        generation += 1
        population = next_generation(population, evolution_toolbox, hall_of_fame, settings, random_generator)
        record_generation(logbook, statistics, population, generation, verbose)

        if get_score(hall_of_fame[0]) > best_score:
            best_score = get_score(hall_of_fame[0])
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

    return hall_of_fame[0], logbook
