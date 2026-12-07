"""Ewolucja EDRL-MD krok po kroku na jednym zbiorze i jednej klasie.

Kroki 1–2: dane i populacja startowa; 3–7: każdy operator na kopii osobnika;
8–9: selekcja i model elitarny; 10: cała ewolucja; 11: przycinanie τ. Wyniki i profil czasu na końcu.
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

# Pokaz na german z data/ (działa bez internetu).
DATASET = "german"
TARGET_CLASS = "good"
# Stałe α i krótszy stop niż w eksperymencie (reszta – edrl_md/settings.py).
ALPHA = 0.001
N_TERM = 100
PRINT_EVERY = 20
PROFILE = True
PROFILE_TOP = 15


def print_state(label, individual, data):
    """Liczba reguł, pokrycie, złożoność L i ocena f osobnika (ocena liczona od nowa)."""
    evaluate_population([individual], data.X, data.is_positive, ALPHA)
    positive, negative = count_covered(individual, data.X, data.is_positive)
    print(
        f"  {label:<10} reguł {len(individual.rules):>2}, pokrywa {positive:>3} poz. / {negative:>3} neg.,"
        f" L = {individual.complexity_weight():>5g}, f = {individual.fitness.values[0]:.4f}"
    )


def describe_segment(rule, i):
    """Opis testu jednej kolumny reguły albo „brak testu”."""
    if not rule.has_test(i):
        return "brak testu"
    only_this_test = rule.copy()
    for j in range(len(rule.attributes)):
        if j != i:
            remove_test(only_this_test, j)
    return only_this_test.describe()


def segment_changed(rule_before, rule_after, i):
    """True, jeśli test kolumny i różni się między wersjami reguły."""
    if rule_before.lower[i] != rule_after.lower[i]:
        return True
    if rule_before.upper[i] != rule_after.upper[i]:
        return True
    return rule_before.flags[i] != rule_after.flags[i]


def print_changed_segments(rule_before, rule_after):
    """Wypisuje kolumny, których test się zmienił."""
    any_change = False
    for i in range(len(rule_before.attributes)):
        if segment_changed(rule_before, rule_after, i):
            any_change = True
            name = rule_before.attributes[i].name
            print(f"    {name}: {describe_segment(rule_before, i)}  ->  {describe_segment(rule_after, i)}")
    if not any_change:
        print("    żaden segment się nie zmienił")


def load_evolution_data():
    """Krok 1: dane i opisy kolumn dla klasy TARGET_CLASS."""
    dataset = load_dataset(DATASET)
    is_positive = dataset.y == TARGET_CLASS
    attributes = build_attributes(dataset.X, dataset.names, dataset.nominal_values, is_positive)
    return EvolutionData(dataset.X, is_positive, attributes, TARGET_CLASS)


def show_initial_population(data, random_generator):
    """Krok 2: populacja startowa i jej ocena."""
    population = create_initial_population(data, POPULATION_SIZE, random_generator)
    evaluate_population(population, data.X, data.is_positive, ALPHA)

    print(f"KROK 2 – populacja startowa: {len(population)} osobników dla klasy {TARGET_CLASS}")
    print("  Pierwsze 5 osobników (każdy ma 1 regułę):")
    for number in range(5):
        print_state(f"nr {number}:", population[number], data)
    print(f"  Najlepsza ocena w populacji: f = {max(get_scores(population)):.4f}")
    return population


def demo_insert_positive(population, data, random_generator):
    """Krok 3: InsertPositive na kopii osobnika."""
    individual = toolbox.clone(population[0])
    print("\nKROK 3 – dodanie przykładu pozytywnego:")
    print_state("przed:", individual, data)
    insert_positive(individual, data.X, data.is_positive, data.attributes, MAX_RULES, random_generator)
    print_state("po:", individual, data)


def demo_remove_negative(data, random_generator):
    """Krok 4: RemoveNegative na regule bez testów (pokrywa też negatywne)."""
    general_individual = creator.Individual([Rule(data.attributes, TARGET_CLASS)], TARGET_CLASS)
    print("\nKROK 4 – usunięcie przykładu negatywnego (start: reguła bez testów):")
    print_state("przed:", general_individual, data)
    remove_negative(general_individual, data.X, data.is_positive, random_generator)
    print_state("po:", general_individual, data)
    print("  reguła po zmianie:", general_individual.rules[0].describe())


def demo_drop_string(population, data, random_generator):
    """Krok 5: DropString na osobniku z dwiema regułami."""
    two_rules = creator.Individual([population[0].rules[0].copy(), population[1].rules[0].copy()], TARGET_CLASS)
    print("\nKROK 5 – usunięcie łańcucha:")
    print_state("przed:", two_rules, data)
    drop_string(two_rules, random_generator)
    print_state("po:", two_rules, data)


def demo_crossover(population, data, random_generator):
    """Krok 6: krzyżowanie dwóch kopii osobników."""
    individual_1 = toolbox.clone(population[0])
    individual_2 = toolbox.clone(population[1])
    rule_1_before = individual_1.rules[0].copy()
    rule_2_before = individual_2.rules[0].copy()

    print("\nKROK 6 – krzyżowanie (osobniki nr 0 i nr 1):")
    print_state("przed 1:", individual_1, data)
    print_state("przed 2:", individual_2, data)
    print("  reguła 1 przed:", rule_1_before.describe())
    print("  reguła 2 przed:", rule_2_before.describe())

    crossover(individual_1, individual_2, random_generator)

    print_state("po 1:", individual_1, data)
    print_state("po 2:", individual_2, data)
    print("  reguła 1 po:   ", individual_1.rules[0].describe())
    print("  reguła 2 po:   ", individual_2.rules[0].describe())
    print("  wymienione segmenty w regule 1 (przyszły z reguły 2):")
    print_changed_segments(rule_1_before, individual_1.rules[0])
    print("  wymienione segmenty w regule 2 (przyszły z reguły 1):")
    print_changed_segments(rule_2_before, individual_2.rules[0])


def demo_mutation(population, data, p_mutation, random_generator):
    """Krok 7: mutacja kopii osobnika."""
    individual = toolbox.clone(population[0])
    rule_before = individual.rules[0].copy()

    print("\nKROK 7 – mutacja:")
    print_state("przed:", individual, data)
    print("  reguła przed:", rule_before.describe())

    mutate(individual, p_mutation, random_generator)

    print_state("po:", individual, data)
    print("  reguła po:   ", individual.rules[0].describe())
    print("  zmienione segmenty:")
    print_changed_segments(rule_before, individual.rules[0])


def demo_selection(population, random_generator):
    """Krok 8: skalowanie liniowe i ruletka; zwraca nową populację."""
    scores = get_scores(population)
    scaled_scores = linear_scaling(scores, C_MAX)

    print("\nKROK 8 – selekcja (populacja startowa):")
    print(f"  oceny:          najgorsza {min(scores):.4f}, średnia {sum(scores) / len(scores):.4f},"
          f" najlepsza {max(scores):.4f}")
    print(f"  po skalowaniu:  najgorsza {min(scaled_scores):.4f}, średnia {sum(scaled_scores) / len(scaled_scores):.4f},"
          f" najlepsza {max(scaled_scores):.4f}")

    new_population = roulette_selection(population, scaled_scores, random_generator)
    new_scores = get_scores(new_population)
    print(f"  po ruletce:     średnia ocena {sum(scores) / len(scores):.4f} -> {sum(new_scores) / len(new_scores):.4f}")

    average_scaled = sum(scaled_scores) / len(scaled_scores)
    print(f"  oczekiwana liczba kopii: najlepszy {max(scaled_scores) / average_scaled:.2f},"
          f" najgorszy {min(scaled_scores) / average_scaled:.2f}")
    return new_population


def demo_elitism(population, new_population, data, random_generator):
    """Krok 9: model elitarny po celowo silnej mutacji populacji."""
    hall_of_fame = tools.HallOfFame(1)
    hall_of_fame.update(population)

    for individual in new_population:
        mutate(individual, 0.5, random_generator)
    evaluate_population(new_population, data.X, data.is_positive, ALPHA)

    print("\nKROK 9 – model elitarny:")
    print(f"  elita (najlepszy przed):       f = {hall_of_fame[0].fitness.values[0]:.4f}")
    print(f"  najlepszy po mocnej mutacji:   f = {max(get_scores(new_population)):.4f}")
    if max(get_scores(new_population)) < hall_of_fame[0].fitness.values[0]:
        print("  najlepszy zginął -> elita wraca na losowe miejsce")
    else:
        print("  nowa populacja ma osobnika co najmniej tak dobrego -> elita niepotrzebna")
    apply_elitism(new_population, hall_of_fame, random_generator)
    hall_of_fame.update(new_population)
    print(f"  najlepszy po modelu elitarnym: f = {max(get_scores(new_population)):.4f}")


def run_evolution(data, settings, random_generator):
    """Krok 10: cała ewolucja; zwraca (najlepszy osobnik, logbook)."""
    print(f"\nKROK 10 – cała ewolucja dla klasy {TARGET_CLASS} (stop po {settings.n_term} pokoleniach bez poprawy):")
    evolution_start = time.perf_counter()
    best, logbook = evolve_rule_set(data, settings, random_generator, verbose=False)
    evolution_time = time.perf_counter() - evolution_start

    last_number = len(logbook) - 1
    print(f"  {'pokolenie':>9}  {'najlepsza':>9}  {'średnia':>9}")
    for number in range(len(logbook)):
        if number % PRINT_EVERY == 0 or number == last_number:
            row = logbook[number]
            print(f"  {row['generation']:>9}  {row['best']:>9.4f}  {row['average']:>9.4f}")
    print(f"\n  Czas ewolucji: {evolution_time:.1f} s ({len(logbook) - 1} pokoleń,"
          f" średnio {evolution_time / (len(logbook) - 1):.2f} s na pokolenie)")

    print("\n  Najlepszy osobnik:")
    print_state("wynik:", best, data)
    for rule in best.rules:
        print("   ", rule.describe())
    return best, logbook


def demo_pruning(best, data):
    """Krok 11: przycinanie τ."""
    pruned = prune_rule_set(best, data.X, data.is_positive, TAU)
    print(f"\nKROK 11 – przycinanie (τ = {TAU}): reguł {len(best.rules)} -> {len(pruned.rules)}")
    for rule in pruned.rules:
        print("   ", rule.describe())
    return pruned


def save_results(settings, logbook, best, pruned):
    """Zapis ustawień, historii pokoleń i reguł do results/."""
    run_folder = create_run_folder("example_evolution")
    save_settings({"DATASET": DATASET, "TARGET_CLASS": TARGET_CLASS, "SEED": SEED, "ALPHA": settings.alpha,
                   "N_TERM": settings.n_term, "P_MUTATION": settings.p_mutation, "TAU": TAU,
                   "pozostałe parametry": "edrl_md/settings.py (tabela 6.2)"}, run_folder)
    save_table(logbook, run_folder, "pokolenia.csv")

    lines = [f"Najlepszy osobnik (f = {best.fitness.values[0]:.4f}), reguł {len(best.rules)}:"]
    lines += ["  " + rule.describe() for rule in best.rules]
    lines.append(f"Po przycinaniu (τ = {TAU}), reguł {len(pruned.rules)}:")
    lines += ["  " + rule.describe() for rule in pruned.rules]
    save_text("\n".join(lines) + "\n", run_folder, "reguly.txt")
    print(f"\nWyniki zapisane w folderze: {run_folder}")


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
    print(f"\nCzas całego skryptu: {total_time:.1f} s (= {int(total_time // 60)} min {total_time % 60:.0f} s)")

    if PROFILE:
        profiler.disable()
        print(f"\nPROFIL – {PROFILE_TOP} funkcji z najdłuższym czasem łącznym (cumtime):")
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(PROFILE_TOP)
        print("Kolumny: ncalls – liczba wywołań, tottime – czas w samej funkcji, cumtime – czas razem z\n"
              "wywoływanymi funkcjami (dlatego funkcje nadrzędne są na górze), percall – czas / ncalls.")


if __name__ == "__main__":
    main()
