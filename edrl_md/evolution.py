"""Ewolucja EDRL-MD dla jednej klasy (alg. 3.1).

Pokolenie: selekcja (skalowanie liniowe + ruletka) -> rekombinacja -> ocena -> model elitarny.
Stop: brak poprawy najlepszej oceny przez N_TERM pokoleń.

Z DEAP korzystamy dla klasy osobnika (creator), toolboxa, HallOfFame, Statistics i Logbook.
Losowanie odbywa się wyłącznie przez przekazany generator numpy (a nie moduł random,
z którego korzystają funkcje DEAP), dzięki czemu ten sam SEED daje ten sam wynik.
"""

from dataclasses import dataclass

import numpy as np
from deap import base, creator, tools

from edrl_md.operators import crossover, drop_string, insert_positive, mutate, remove_negative
from edrl_md.rule import create_rule_around_example
from edrl_md.rule_set import RuleSet, fitness


# Jedno kryterium, maksymalizowane.
creator.create("FitnessMax", base.Fitness, weights=(1.0,))

# Osobnik = RuleSet z polem fitness.
creator.create("Individual", RuleSet, fitness=creator.FitnessMax)

toolbox = base.Toolbox()


def clone_individual(individual):
    """Szybka kopia osobnika (Rule.copy zamiast deepcopy) razem z oceną."""
    copied_rules = []
    for rule in individual.rules:
        copied_rules.append(rule.copy())
    copy = creator.Individual(copied_rules, individual.target_class)
    if individual.fitness.valid:
        copy.fitness.values = individual.fitness.values
    return copy


# Domyślny clone DEAP (deepcopy) zajmował ok. 80% czasu ewolucji.
toolbox.register("clone", clone_individual)


@dataclass
class EvolutionData:
    """Dane jednej ewolucji: X, maska klasy pozytywnej, opisy kolumn i klasa."""

    X: object
    is_positive: object
    attributes: list
    target_class: object


def create_initial_population(data, population_size, random_generator):
    """Populacja startowa: każdy osobnik to jedna reguła wokół losowego przykładu pozytywnego."""
    positive_numbers = np.flatnonzero(data.is_positive)

    population = []
    for i in range(population_size):
        number = random_generator.choice(positive_numbers)

        rule = create_rule_around_example(data.X[number], data.attributes, data.target_class)
        population.append(creator.Individual([rule], data.target_class))
    return population


def evaluate_population(population, X, is_positive, alpha):
    """Liczy ocenę f każdego osobnika i zapisuje ją w individual.fitness.values."""
    for individual in population:
        score = fitness(individual, X, is_positive, alpha)
        individual.fitness.values = (score,)


def get_scores(population):
    """Oceny osobników w kolejności populacji."""
    scores = []
    for individual in population:
        scores.append(individual.fitness.values[0])
    return scores


def linear_scaling(scores, c_max):
    """Skalowanie liniowe ocen f' = a·f + b (wzory 2.4–2.7).

    Zachowuje średnią, a najlepszemu daje c_max razy średnią. Gdy najgorsza ocena wyszłaby
    ujemna, skaluje słabiej, tak by najgorsza wynosiła 0 (wariant Goldberga).
    """
    average = sum(scores) / len(scores)
    best = max(scores)
    worst = min(scores)

    if best == average:
        return list(scores)

    # wzór dzieli przez (c_max − 1); c_max = 1 oznacza równe szanse
    if c_max <= 1:
        return [average] * len(scores)

    lowest_allowed = (c_max * average - best) / (c_max - 1)

    # wariant podstawowy, gdy najgorsza ocena nie spadnie poniżej zera
    if worst > lowest_allowed:
        a = (c_max - 1) * average / (best - average)
        b = average * (best - c_max * average) / (best - average)
    else:
        a = average / (average - worst)
        b = -worst * average / (average - worst)

    scaled = a * np.array(scores) + b
    # zaokrąglenia mogą dać np. −1e-17
    scaled = np.maximum(scaled, 0)
    return scaled.tolist()


def roulette_selection(population, scaled_scores, random_generator):
    """Selekcja ruletkowa: losuje kopie osobników z prawdopodobieństwem proporcjonalnym do oceny."""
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
    """Model elitarny: jeśli nowa populacja jest gorsza od najlepszego dotąd, wstawia jego kopię w losowe miejsce."""
    elite = hall_of_fame[0]
    elite_score = elite.fitness.values[0]

    if max(get_scores(population)) >= elite_score:
        return

    number = random_generator.randint(len(population))
    population[number] = toolbox.clone(elite)


def recombine(population, evolution_toolbox, settings, random_generator):
    """Operatory jednego pokolenia w kolejności alg. 3.1: InsertPositive/RemoveNegative, DropString, mutacja, krzyżowanie."""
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

    # kolejne pary z losowo ułożonej puli; osobnik bez pary się nie krzyżuje
    for k in range(0, len(pool) - 1, 2):
        evolution_toolbox.crossover(population[pool[k]], population[pool[k + 1]])


def select(population, c_max, random_generator):
    """Skalowanie liniowe + ruletka."""
    scaled_scores = linear_scaling(get_scores(population), c_max)
    return roulette_selection(population, scaled_scores, random_generator)


def create_toolbox(data, settings, random_generator):
    """Toolbox DEAP jednej ewolucji: operatory, selekcja i ocena z przypiętymi parametrami."""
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
    # None = 1/N: średnio jedna mutacja na regułę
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
    """Ocena osobnika jako liczba (dla tools.Statistics)."""
    return individual.fitness.values[0]


def create_statistics():
    """Statystyki pokolenia (najlepsza i średnia ocena) oraz pusty Logbook."""
    statistics = tools.Statistics(get_score)
    statistics.register("best", np.max)
    statistics.register("average", np.mean)

    logbook = tools.Logbook()
    logbook.header = ["generation", "best", "average"]
    return statistics, logbook


def record_generation(logbook, statistics, population, generation, verbose):
    """Dopisuje wiersz pokolenia do logbooka (i wypisuje go, gdy verbose)."""
    record = statistics.compile(population)
    logbook.record(generation=generation, best=record["best"], average=record["average"])
    if verbose:
        print(logbook.stream)


def next_generation(population, evolution_toolbox, hall_of_fame, settings, random_generator):
    """Jedno pokolenie; zwraca nową, ocenioną populację."""
    population = evolution_toolbox.select(population)

    recombine(population, evolution_toolbox, settings, random_generator)
    evolution_toolbox.evaluate(population)

    # przed aktualizacją HallOfFame – hall_of_fame[0] to jeszcze najlepszy z poprzednich pokoleń
    apply_elitism(population, hall_of_fame, random_generator)
    hall_of_fame.update(population)
    return population


def evolve_rule_set(data, settings, random_generator, verbose=False):
    """Cała ewolucja dla jednej klasy; zwraca (najlepszy osobnik, logbook)."""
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
