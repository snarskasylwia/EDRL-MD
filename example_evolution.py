"""EDRL-MD evolution step by step on one dataset and one class.

Steps 1–2: data and initial population; 3–7: each operator on a copy of an individual;
8–9: selection and the elitist model; 10: the whole evolution; 11: τ pruning. Results and time profile at the end.
"""

import cProfile
import pstats
import time

from deap import creator, tools
from sklearn.utils import check_random_state

from edrl_md.data import load_dataset
from edrl_md.evolution import (
    EvolutionData,
    apply_elitism,
    create_initial_population,
    evaluate_population,
    evolve_rule_set,
    get_scores,
    linear_scaling,
    roulette_selection,
    toolbox,
)
from edrl_md.operators import crossover, drop_string, insert_positive, mutate, remove_negative, remove_test
from edrl_md.rule import Rule, build_attributes
from edrl_md.rule_set import count_covered, prune_rule_set
from edrl_md.settings import C_MAX, MAX_RULES, POPULATION_SIZE, SEED, TAU, EvolutionSettings
from reporting import create_run_folder, save_settings, save_table, save_text

DATASET = "german"
TARGET_CLASS = "good"
# Fixed α and an earlier stop than in the experiment (the rest – edrl_md/settings.py).
ALPHA = 0.001
N_TERM = 100
PRINT_EVERY = 20
PROFILE = True
PROFILE_TOP = 15


def print_state(label, individual, data):
    """Number of rules, coverage, complexity L and fitness f of an individual (fitness recomputed)."""
    evaluate_population([individual], data.X, data.is_positive, ALPHA)
    positive, negative = count_covered(individual, data.X, data.is_positive)
    print(
        f"  {label:<10} rules {len(individual.rules):>2}, covers {positive:>3} pos. / {negative:>3} neg.,"
        f" L = {individual.complexity_weight():>5g}, f = {individual.fitness.values[0]:.4f}"
    )


def describe_segment(rule, i):
    """Description of the test on one column of a rule, or "no test"."""
    if not rule.has_test(i):
        return "no test"
    only_this_test = rule.copy()
    for j in range(len(rule.attributes)):
        if j != i:
            remove_test(only_this_test, j)
    return only_this_test.describe()


def segment_changed(rule_before, rule_after, i):
    """True if the test on column i differs between the two versions of the rule."""
    if rule_before.lower[i] != rule_after.lower[i]:
        return True
    if rule_before.upper[i] != rule_after.upper[i]:
        return True
    return rule_before.flags[i] != rule_after.flags[i]


def print_changed_segments(rule_before, rule_after):
    """Prints the columns whose test has changed."""
    any_change = False
    for i in range(len(rule_before.attributes)):
        if segment_changed(rule_before, rule_after, i):
            any_change = True
            name = rule_before.attributes[i].name
            print(f"    {name}: {describe_segment(rule_before, i)}  ->  {describe_segment(rule_after, i)}")
    if not any_change:
        print("    no segment changed")


def load_evolution_data():
    """Step 1: data and column descriptions for the class TARGET_CLASS."""
    dataset = load_dataset(DATASET)
    is_positive = dataset.y == TARGET_CLASS
    attributes = build_attributes(dataset.X, dataset.names, dataset.nominal_values, is_positive)
    return EvolutionData(dataset.X, is_positive, attributes, TARGET_CLASS)


def show_initial_population(data, random_generator):
    """Step 2: initial population and its evaluation."""
    population = create_initial_population(data, POPULATION_SIZE, random_generator)
    evaluate_population(population, data.X, data.is_positive, ALPHA)

    print(f"STEP 2 – initial population: {len(population)} individuals for class {TARGET_CLASS}")
    print("  First 5 individuals (each has 1 rule):")
    for number in range(5):
        print_state(f"no. {number}:", population[number], data)
    print(f"  Best fitness in the population: f = {max(get_scores(population)):.4f}")
    return population


def demo_insert_positive(population, data, random_generator):
    """Step 3: InsertPositive on a copy of an individual."""
    individual = toolbox.clone(population[0])
    print("\nSTEP 3 – InsertPositive:")
    print_state("before:", individual, data)
    insert_positive(individual, data.X, data.is_positive, data.attributes, MAX_RULES, random_generator)
    print_state("after:", individual, data)


def demo_remove_negative(data, random_generator):
    """Step 4: RemoveNegative on a rule without tests (it also covers negatives)."""
    general_individual = creator.Individual([Rule(data.attributes, TARGET_CLASS)], TARGET_CLASS)
    print("\nSTEP 4 – RemoveNegative (start: a rule without tests):")
    print_state("before:", general_individual, data)
    remove_negative(general_individual, data.X, data.is_positive, random_generator)
    print_state("after:", general_individual, data)
    print("  rule after the change:", general_individual.rules[0].describe())


def demo_drop_string(population, data, random_generator):
    """Step 5: DropString on an individual with two rules."""
    two_rules = creator.Individual([population[0].rules[0].copy(), population[1].rules[0].copy()], TARGET_CLASS)
    print("\nSTEP 5 – DropString:")
    print_state("before:", two_rules, data)
    drop_string(two_rules, random_generator)
    print_state("after:", two_rules, data)


def demo_crossover(population, data, random_generator):
    """Step 6: crossover of copies of two individuals."""
    individual_1 = toolbox.clone(population[0])
    individual_2 = toolbox.clone(population[1])
    rule_1_before = individual_1.rules[0].copy()
    rule_2_before = individual_2.rules[0].copy()

    print("\nSTEP 6 – crossover (individuals no. 0 and no. 1):")
    print_state("before 1:", individual_1, data)
    print_state("before 2:", individual_2, data)
    print("  rule 1 before:", rule_1_before.describe())
    print("  rule 2 before:", rule_2_before.describe())

    crossover(individual_1, individual_2, random_generator)

    print_state("after 1:", individual_1, data)
    print_state("after 2:", individual_2, data)
    print("  rule 1 after: ", individual_1.rules[0].describe())
    print("  rule 2 after: ", individual_2.rules[0].describe())
    print("  segments exchanged in rule 1 (came from rule 2):")
    print_changed_segments(rule_1_before, individual_1.rules[0])
    print("  segments exchanged in rule 2 (came from rule 1):")
    print_changed_segments(rule_2_before, individual_2.rules[0])


def demo_mutation(population, data, p_mutation, random_generator):
    """Step 7: mutation of a copy of an individual."""
    individual = toolbox.clone(population[0])
    rule_before = individual.rules[0].copy()

    print("\nSTEP 7 – mutation:")
    print_state("before:", individual, data)
    print("  rule before:", rule_before.describe())

    mutate(individual, p_mutation, random_generator)

    print_state("after:", individual, data)
    print("  rule after: ", individual.rules[0].describe())
    print("  changed segments:")
    print_changed_segments(rule_before, individual.rules[0])


def demo_selection(population, random_generator):
    """Step 8: linear scaling and roulette; returns the new population."""
    scores = get_scores(population)
    scaled_scores = linear_scaling(scores, C_MAX)

    print("\nSTEP 8 – selection (initial population):")
    print(f"  fitness:        worst {min(scores):.4f}, average {sum(scores) / len(scores):.4f},"
          f" best {max(scores):.4f}")
    print(f"  after scaling:  worst {min(scaled_scores):.4f}, average {sum(scaled_scores) / len(scaled_scores):.4f},"
          f" best {max(scaled_scores):.4f}")

    new_population = roulette_selection(population, scaled_scores, random_generator)
    new_scores = get_scores(new_population)
    print(f"  after roulette: average fitness {sum(scores) / len(scores):.4f} -> {sum(new_scores) / len(new_scores):.4f}")

    average_scaled = sum(scaled_scores) / len(scaled_scores)
    print(f"  expected number of copies: best {max(scaled_scores) / average_scaled:.2f},"
          f" worst {min(scaled_scores) / average_scaled:.2f}")
    return new_population


def demo_elitism(population, new_population, data, random_generator):
    """Step 9: the elitist model after a deliberately strong mutation of the population."""
    hall_of_fame = tools.HallOfFame(1)
    hall_of_fame.update(population)

    for individual in new_population:
        mutate(individual, 0.5, random_generator)
    evaluate_population(new_population, data.X, data.is_positive, ALPHA)

    print("\nSTEP 9 – elitist model:")
    print(f"  elite (best before):            f = {hall_of_fame[0].fitness.values[0]:.4f}")
    print(f"  best after strong mutation:     f = {max(get_scores(new_population)):.4f}")
    if max(get_scores(new_population)) < hall_of_fame[0].fitness.values[0]:
        print("  the best was lost -> the elite returns to a random place")
    else:
        print("  the new population has an individual at least as good -> elite not needed")
    apply_elitism(new_population, hall_of_fame, random_generator)
    hall_of_fame.update(new_population)
    print(f"  best after the elitist model:   f = {max(get_scores(new_population)):.4f}")


def run_evolution(data, settings, random_generator):
    """Step 10: the whole evolution; returns (best individual, logbook)."""
    print(f"\nSTEP 10 – the whole evolution for class {TARGET_CLASS} (stop after {settings.n_term} generations without improvement):")
    evolution_start = time.perf_counter()
    best, logbook = evolve_rule_set(data, settings, random_generator, verbose=False)
    evolution_time = time.perf_counter() - evolution_start

    last_number = len(logbook) - 1
    print(f"  {'generation':>10}  {'best':>9}  {'average':>9}")
    for number in range(len(logbook)):
        if number % PRINT_EVERY == 0 or number == last_number:
            row = logbook[number]
            print(f"  {row['generation']:>10}  {row['best']:>9.4f}  {row['average']:>9.4f}")
    print(f"\n  Evolution time: {evolution_time:.1f} s ({len(logbook) - 1} generations,"
          f" on average {evolution_time / (len(logbook) - 1):.2f} s per generation)")

    print("\n  Best individual:")
    print_state("result:", best, data)
    for rule in best.rules:
        print("   ", rule.describe())
    return best, logbook


def demo_pruning(best, data):
    """Step 11: τ pruning."""
    pruned = prune_rule_set(best, data.X, data.is_positive, TAU)
    print(f"\nSTEP 11 – pruning (τ = {TAU}): rules {len(best.rules)} -> {len(pruned.rules)}")
    for rule in pruned.rules:
        print("   ", rule.describe())
    return pruned


def save_results(settings, logbook, best, pruned):
    """Saves the settings, generation history and rules to results/."""
    run_folder = create_run_folder("example_evolution")
    save_settings({"DATASET": DATASET, "TARGET_CLASS": TARGET_CLASS, "SEED": SEED, "ALPHA": settings.alpha,
                   "N_TERM": settings.n_term, "P_MUTATION": settings.p_mutation, "TAU": TAU,
                   "other parameters": "edrl_md/settings.py (Table 6.2)"}, run_folder)
    save_table(logbook, run_folder, "generations.csv")

    lines = [f"Best individual (f = {best.fitness.values[0]:.4f}), rules: {len(best.rules)}:"]
    lines += ["  " + rule.describe() for rule in best.rules]
    lines.append(f"After pruning (τ = {TAU}), rules: {len(pruned.rules)}:")
    lines += ["  " + rule.describe() for rule in pruned.rules]
    save_text("\n".join(lines) + "\n", run_folder, "rules.txt")
    print(f"\nResults saved in: {run_folder}")


def main():
    start_time = time.perf_counter()
    profiler = cProfile.Profile()
    if PROFILE:
        profiler.enable()

    data = load_evolution_data()
    p_mutation = 1 / len(data.attributes)
    settings = EvolutionSettings(alpha=ALPHA, n_term=N_TERM, p_mutation=p_mutation)
    random_generator = check_random_state(SEED)

    population = show_initial_population(data, random_generator)
    demo_insert_positive(population, data, random_generator)
    demo_remove_negative(data, random_generator)
    demo_drop_string(population, data, random_generator)
    demo_crossover(population, data, random_generator)
    demo_mutation(population, data, p_mutation, random_generator)
    new_population = demo_selection(population, random_generator)
    demo_elitism(population, new_population, data, random_generator)
    best, logbook = run_evolution(data, settings, random_generator)
    pruned = demo_pruning(best, data)
    save_results(settings, logbook, best, pruned)

    total_time = time.perf_counter() - start_time
    print(f"\nTotal script time: {total_time:.1f} s (= {int(total_time // 60)} min {total_time % 60:.0f} s)")

    if PROFILE:
        profiler.disable()
        print(f"\nPROFILE – {PROFILE_TOP} functions with the longest cumulative time (cumtime):")
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(PROFILE_TOP)
        print("Columns: ncalls – number of calls, tottime – time in the function itself, cumtime – time including\n"
              "the called functions (so the calling functions are at the top), percall – time / ncalls.")


if __name__ == "__main__":
    main()
