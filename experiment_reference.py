"""Odtworzenie eksperymentu z rozprawy doktorskiej dr hab. inż. Kwedlo (2003, rozdz. 6) na kilku zbiorach, ze wszystkimi klasyfikatorami.

Dla każdego zbioru:
  1. klasyfikatory porównawcze – 10×CV-10, ustawienia domyślne bibliotek,
  2. EDRL-MD – siatka (α, R_MAX), każda para 10×CV-10 na tych samych podziałach; wybór
     pary z najmniejszym błędem; złożoność z modelu uczonego na całym zbiorze,
  3. reguły modeli uczonych na całym zbiorze i porównanie z wynikami z rozprawy.
Wyniki: results/<data_godzina>_experiment_reference/.

Parametry EDRL-MD – edrl_md/settings.py (tabela 6.2), N_TERM = 2000. Dokładne wartości
α i R_MAX oraz podziały na foldy z rozprawy nie są znane, więc wyniki mogą
różnić się o zmienność losową.
"""

import os
import time

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from baselines.models import make_baseline_models
from edrl_md import EDRLMDClassifier
from edrl_md.data import load_dataset
from edrl_md.settings import N_TERM, SEED
from reporting import create_run_folder, save_settings, save_table, save_text

# Zbiory z rozdz. 6 w tych samych wersjach (pliki w data/).
DATASETS = ["heart-statlog", "diabetes", "german"]

# Wyniki EDRL-MD z rozprawy doktorskiej dr hab. inż. Kwedlo (2003) – eksperymenty bez macierzy strat.
REFERENCE_RESULTS = {
    "german": {"error": 0.256, "std": 0.015, "rules": 3, "tests": 8, "source": "tab. 6.6 i 6.7, s. 117–118"},
    "heart-statlog": {"error": 0.203, "std": 0.015, "rules": 4, "tests": 9, "source": "tab. 6.11 i 6.12, s. 120"},
    "diabetes": {"error": 0.243, "std": 0.007, "rules": 2, "tests": 4, "source": "tab. 6.15 i 6.16, s. 121–122"},
}

# Siatka doboru: α od 0.1, kolejne dzielone przez 10; R_MAX – kilka wartości.
ALPHAS = [0.1, 0.01, 0.001, 0.0001]
MAX_RULES_VALUES = [2, 5, 10]

# 10×CV-10 ze stratyfikacją; N_JOBS = -1 – wszystkie rdzenie.
N_REPEATS = 10
N_FOLDS = 10
N_JOBS = -1


def errors_per_repeat(fold_errors, n_repeats, n_folds):
    """Średni błąd każdego powtórzenia CV (foldy kolejnych powtórzeń idą po sobie)."""
    means = []
    for repeat in range(n_repeats):
        start = repeat * n_folds
        means.append(np.mean(fold_errors[start:start + n_folds]))
    return means


def cross_validate_errors(model, dataset, folds):
    """10×CV-10 modelu; zwraca (błędy foldów, średni błąd, odchylenie między powtórzeniami, czas)."""
    model_start = time.perf_counter()
    results = cross_validate(model, dataset.X, dataset.y, cv=folds, scoring="accuracy", n_jobs=N_JOBS)
    model_time = time.perf_counter() - model_start
    fold_errors = 1 - results["test_score"]
    repeat_errors = errors_per_repeat(fold_errors, N_REPEATS, N_FOLDS)
    return fold_errors, np.mean(repeat_errors), np.std(repeat_errors), model_time


def make_fold_rows(fold_errors, labels, n_folds):
    """Wiersze foldy.csv: etykiety modelu + powtórzenie, fold, błąd."""
    rows = []
    for number, error in enumerate(fold_errors):
        row = dict(labels)
        row["powtorzenie"] = number // n_folds + 1
        row["fold"] = number % n_folds + 1
        row["blad"] = error
        rows.append(row)
    return rows


def format_duration(seconds):
    """Sekundy -> „X h Y min”."""
    hours = int(seconds // 3600)
    minutes = int(seconds % 3600 // 60)
    return f"{hours} h {minutes} min"


def make_edrl_md(alpha, max_rules, dataset, n_term):
    """EDRL-MD z parametrami domyślnymi i podaną parą (α, R_MAX)."""
    return EDRLMDClassifier(alpha=alpha, max_rules=max_rules, n_term=n_term,
                            nominal_values=dataset.nominal_values, feature_names=dataset.names,
                            random_state=SEED)


def find_best(summary_rows):
    """Wiersz siatki z najmniejszym średnim błędem (remis – pierwszy)."""
    best = summary_rows[0]
    for row in summary_rows:
        if row["blad_sredni"] < best["blad_sredni"]:
            best = row
    return best


def run_edrl_md_grid(dataset, folds, dataset_folder, start_time):
    """Siatka (α, R_MAX) dla zbioru; zapis po każdej parze."""
    summary_rows = []
    fold_rows = []
    n_pairs = len(ALPHAS) * len(MAX_RULES_VALUES)
    print(f"  EDRL-MD – siatka {n_pairs} par (α, R_MAX), każda {N_REPEATS}×CV-{N_FOLDS},"
          f" N_TERM = {N_TERM}")
    pair_number = 0
    for alpha in ALPHAS:
        for max_rules in MAX_RULES_VALUES:
            pair_number += 1
            model = make_edrl_md(alpha, max_rules, dataset, N_TERM)
            fold_errors, mean_error, std_error, pair_time = cross_validate_errors(model, dataset, folds)
            summary_rows.append({"alpha": alpha, "R_MAX": max_rules, "blad_sredni": mean_error,
                                 "blad_odchylenie": std_error, "czas_s": pair_time})
            fold_rows.extend(make_fold_rows(fold_errors, {"alpha": alpha, "R_MAX": max_rules}, N_FOLDS))
            save_table(summary_rows, dataset_folder, "siatka.csv")
            save_table(fold_rows, dataset_folder, "foldy.csv")
            elapsed = time.perf_counter() - start_time
            print(f"    α = {alpha:<7} R_MAX = {max_rules:<3} błąd {mean_error:.3f} ± {std_error:.3f}   "
                  f"{format_duration(pair_time)}   [para {pair_number}/{n_pairs}, "
                  f"od startu {format_duration(elapsed)}]", flush=True)
    return summary_rows


def run_baselines(dataset, folds, dataset_folder):
    """Klasyfikatory porównawcze na tych samych foldach + ich reguły z całego zbioru."""
    summary_rows = []
    fold_rows = []
    rule_texts = []
    models = make_baseline_models(dataset.names, dataset.nominal_values, SEED)
    for name, model in models.items():
        fold_errors, mean_error, std_error, model_time = cross_validate_errors(model, dataset, folds)
        fold_rows.extend(make_fold_rows(fold_errors, {"klasyfikator": name}, N_FOLDS))

        model.fit(dataset.X, dataset.y)
        n_rules, n_tests = model.complexity()
        if model.describe_rules() != "":
            rule_texts.append(f"===== {name} =====\n{model.describe_rules()}\n")

        summary_rows.append({"klasyfikator": name, "blad_sredni": mean_error, "blad_odchylenie": std_error,
                             "reguly": n_rules, "testy": n_tests, "czas_s": model_time})
        print(f"    {name:<25} błąd {mean_error:.3f} ± {std_error:.3f}")

    save_table(summary_rows, dataset_folder, "porownawcze.csv")
    save_table(fold_rows, dataset_folder, "porownawcze_foldy.csv")
    save_text("\n".join(rule_texts), dataset_folder, "reguly_porownawcze.txt")
    return summary_rows


def compare_with_reference(dataset_name, best, n_rules, n_tests):
    """Tekst porównania najlepszego EDRL-MD z wynikiem z rozprawy doktorskiej dr hab. inż. Kwedlo (2003)."""
    reference = REFERENCE_RESULTS[dataset_name]
    return (
        f"Zbiór: {dataset_name}   (rozprawa doktorska dr hab. inż. Kwedlo, 2003: {reference['source']})\n"
        f"Najlepsza para EDRL-MD: α = {best['alpha']}, R_MAX = {int(best['R_MAX'])}\n\n"
        f"{'':<16} {'błąd':<18} {'reguły':<8} testy\n"
        f"{'nowy kod':<16} {best['blad_sredni']:.3f} ± {best['blad_odchylenie']:.3f}     {n_rules:<8} {n_tests}\n"
        f"{'rozprawa':<16} {reference['error']:.3f} ± {reference['std']:.3f}     "
        f"{reference['rules']:<8} {reference['tests']}\n"
    )


def summary_row(dataset_name, classifier, error, std, rules, tests):
    """Wiersz tabeli zbiorczej."""
    return {"zbior": dataset_name, "klasyfikator": classifier, "blad_sredni": error,
            "blad_odchylenie": std, "reguly": rules, "testy": tests}


def run_dataset(dataset_name, run_folder, start_time):
    """Cały eksperyment dla jednego zbioru; zwraca wiersze tabeli zbiorczej."""
    print("\n" + "#" * 79)
    print(f"# ZBIÓR: {dataset_name}")
    print("#" * 79)
    dataset = load_dataset(dataset_name)
    print(f"  {dataset.X.shape[0]} przykładów, {dataset.X.shape[1]} atrybutów")
    dataset_folder = os.path.join(run_folder, dataset_name)
    os.makedirs(dataset_folder, exist_ok=True)

    folds = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)

    print("  Klasyfikatory porównawcze (ustawienia domyślne):")
    baseline_rows = run_baselines(dataset, folds, dataset_folder)

    grid_rows = run_edrl_md_grid(dataset, folds, dataset_folder, start_time)
    best = find_best(grid_rows)
    best_model = make_edrl_md(best["alpha"], best["R_MAX"], dataset, N_TERM).fit(dataset.X, dataset.y)
    n_rules, n_tests = best_model.complexity()
    save_text(best_model.describe_rules(dataset.X, dataset.y) + "\n", dataset_folder, "reguly_edrl_md.txt")

    comparison = compare_with_reference(dataset_name, best, n_rules, n_tests)
    print("\n" + comparison)
    print("  Reguły EDRL-MD (cały zbiór, najlepsza para):")
    print(best_model.describe_rules(dataset.X, dataset.y))
    save_text(comparison, dataset_folder, "porownanie_z_rozprawa.txt")

    reference = REFERENCE_RESULTS[dataset_name]
    rows = [
        summary_row(dataset_name, "EDRL-MD (rozprawa dr hab. inż. Kwedlo)", reference["error"], reference["std"],
                    reference["rules"], reference["tests"]),
        summary_row(dataset_name, "EDRL-MD (nowy kod)", best["blad_sredni"], best["blad_odchylenie"],
                    n_rules, n_tests),
    ]
    for row in baseline_rows:
        rows.append(summary_row(dataset_name, row["klasyfikator"], row["blad_sredni"], row["blad_odchylenie"],
                                row["reguly"], row["testy"]))
    return rows


def print_summary(all_rows):
    """Tabela zbiorcza: trafność ± odchylenie."""
    print("\n" + "=" * 79)
    print("PODSUMOWANIE – trafność (= 1 − błąd), 10×CV-10")
    print("=" * 79)
    for row in all_rows:
        accuracy = 1 - row["blad_sredni"]
        print(f"  {row['zbior']:<15} {row['klasyfikator']:<25} {accuracy:.3f} ± {row['blad_odchylenie']:.3f}")


def main():
    start_time = time.perf_counter()
    run_folder = create_run_folder("experiment_reference")
    save_settings({
        "DATASETS": DATASETS, "ALPHAS": ALPHAS, "MAX_RULES_VALUES (R_MAX)": MAX_RULES_VALUES,
        "N_TERM": N_TERM, "N_REPEATS": N_REPEATS, "N_FOLDS": N_FOLDS, "SEED": SEED,
        "pozostałe parametry EDRL-MD": "edrl_md/settings.py (tabela 6.2)",
        "klasyfikatory porównawcze": "ustawienia domyślne (bez dostrajania)",
    }, run_folder)

    all_rows = []
    for dataset_name in DATASETS:
        all_rows.extend(run_dataset(dataset_name, run_folder, start_time))
        save_table(all_rows, run_folder, "podsumowanie.csv")

    print_summary(all_rows)
    print(f"\nWyniki zapisane w folderze: {run_folder}")
    print(f"Czas całego skryptu: {format_duration(time.perf_counter() - start_time)}")


if __name__ == "__main__":
    main()
