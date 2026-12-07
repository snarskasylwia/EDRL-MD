"""Odtworzenie eksperymentu referencyjnego (rozdz. 6 [1]) na kilku zbiorach, ze wszystkimi klasyfikatorami.

Dla każdego zbioru:
  1. klasyfikatory porównawcze – 10×CV-10, ustawienia domyślne bibliotek,
  2. EDRL-MD – siatka (α, R_MAX), każda para 10×CV-10 na tych samych podziałach; wybór
     pary z najmniejszym błędem; złożoność z modelu uczonego na całym zbiorze,
  3. reguły modeli uczonych na całym zbiorze i porównanie z wynikami referencyjnymi.
Wyniki: results/<data_godzina>_experiment_reference/.

Parametry EDRL-MD – edrl_md/settings.py (tabela 6.2), N_TERM = 2000. Dokładne wartości
α i R_MAX oraz podziały na foldy z publikacji referencyjnej nie są znane, więc wyniki mogą
różnić się o zmienność losową.

Czas: kilka do kilkunastu godzin na zbiór. Policzone wcześniej siatki można wczytać
(PREVIOUS_RESULTS), a przerwany przebieg wznowić (RESUME_FOLDER).
Szybki test działania: QUICK_CHECK = True.
"""

import os
import time
import warnings
from dataclasses import dataclass

QUIET_WARNING = "Unable to find acceptable character detection dependency"
warnings.filterwarnings("ignore", message=QUIET_WARNING)
os.environ["PYTHONWARNINGS"] = "ignore:" + QUIET_WARNING

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from baselines.models import make_baseline_models
from edrl_md import EDRLMDClassifier
from edrl_md.data import load_dataset
from edrl_md.settings import N_TERM, SEED
from reporting import create_run_folder, save_settings, save_table, save_text

# Zbiory z rozdz. 6 [1] w tych samych wersjach (pliki w data/).
DATASETS = ["heart-statlog", "diabetes", "german"]

# Wyniki EDRL-MD z publikacji referencyjnej (eksperymenty bez macierzy strat).
REFERENCE_RESULTS = {
    "german": {"error": 0.256, "std": 0.015, "rules": 3, "tests": 8, "source": "tab. 6.6 i 6.7, s. 117–118"},
    "heart-statlog": {"error": 0.203, "std": 0.015, "rules": 4, "tests": 9, "source": "tab. 6.11 i 6.12, s. 120"},
    "diabetes": {"error": 0.243, "std": 0.007, "rules": 2, "tests": 4, "source": "tab. 6.15 i 6.16, s. 121–122"},
}

# Foldery z policzonymi wcześniej siatkami (siatka.csv, foldy.csv) – {zbiór: folder}.
# Przy tych samych SEED i foldach wynik byłby identyczny, więc nie trzeba liczyć ich ponownie.
PREVIOUS_RESULTS = {}

# Siatka doboru: α od 0.1, kolejne dzielone przez 10; R_MAX – kilka wartości.
ALPHAS = [0.1, 0.01, 0.001, 0.0001]
MAX_RULES_VALUES = [2, 5, 10]

# 10×CV-10 ze stratyfikacją; N_JOBS = -1 – wszystkie rdzenie.
N_REPEATS = 10
N_FOLDS = 10
N_JOBS = -1

# True: N_TERM = 3, 1×CV-2, dwie pary – tylko sprawdzenie, że skrypt działa.
QUICK_CHECK = False

# Folder przerwanego uruchomienia do wznowienia (policzone pary są pomijane).
RESUME_FOLDER = None


@dataclass
class ExperimentConfig:
    """Ustawienia jednego uruchomienia (przekazywane do funkcji zamiast zmiennych globalnych)."""

    alphas: list
    max_rules_values: list
    n_term: int
    n_repeats: int
    n_folds: int
    n_jobs: int
    previous_results: dict
    start_time: float


def make_config(quick_check):
    """Ustawienia pełnego eksperymentu albo szybkiego testu działania."""
    if quick_check:
        return ExperimentConfig(alphas=ALPHAS[:2], max_rules_values=MAX_RULES_VALUES[:1], n_term=3,
                                n_repeats=1, n_folds=2, n_jobs=N_JOBS, previous_results={},
                                start_time=time.perf_counter())
    return ExperimentConfig(alphas=ALPHAS, max_rules_values=MAX_RULES_VALUES, n_term=N_TERM,
                            n_repeats=N_REPEATS, n_folds=N_FOLDS, n_jobs=N_JOBS,
                            previous_results=PREVIOUS_RESULTS, start_time=time.perf_counter())


def errors_per_repeat(fold_errors, n_repeats, n_folds):
    """Średni błąd każdego powtórzenia CV (foldy kolejnych powtórzeń idą po sobie)."""
    means = []
    for repeat in range(n_repeats):
        start = repeat * n_folds
        means.append(np.mean(fold_errors[start:start + n_folds]))
    return means


def cross_validate_errors(model, dataset, folds, config):
    """10×CV-10 modelu; zwraca (błędy foldów, średni błąd, odchylenie między powtórzeniami, czas)."""
    model_start = time.perf_counter()
    results = cross_validate(model, dataset.X, dataset.y, cv=folds, scoring="accuracy", n_jobs=config.n_jobs)
    model_time = time.perf_counter() - model_start
    fold_errors = 1 - results["test_score"]
    repeat_errors = errors_per_repeat(fold_errors, config.n_repeats, config.n_folds)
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


def load_previous(folder):
    """Wiersze siatki z siatka.csv i foldy.csv w folderze (puste, gdy plików nie ma)."""
    summary_path = os.path.join(folder, "siatka.csv")
    folds_path = os.path.join(folder, "foldy.csv")
    if not os.path.exists(summary_path):
        return [], []
    summary = pd.read_csv(summary_path, sep=";", decimal=",", encoding="utf-8-sig").to_dict("records")
    folds = pd.read_csv(folds_path, sep=";", decimal=",", encoding="utf-8-sig").to_dict("records")
    return summary, folds


def is_done(summary_rows, alpha, max_rules):
    """True, jeśli para (α, R_MAX) jest już policzona."""
    for row in summary_rows:
        if np.isclose(row["alpha"], alpha) and row["R_MAX"] == max_rules:
            return True
    return False


def find_best(summary_rows):
    """Wiersz siatki z najmniejszym średnim błędem (remis – pierwszy)."""
    best = summary_rows[0]
    for row in summary_rows:
        if row["blad_sredni"] < best["blad_sredni"]:
            best = row
    return best


def load_grid_rows(dataset, dataset_folder, config):
    """Policzone pary: z bieżącego folderu (wznowienie) albo z PREVIOUS_RESULTS."""
    summary_rows, fold_rows = load_previous(dataset_folder)
    if len(summary_rows) == 0 and dataset.name in config.previous_results:
        summary_rows, fold_rows = load_previous(config.previous_results[dataset.name])
        print(f"  wczytano {len(summary_rows)} par z {config.previous_results[dataset.name]}")
        save_table(summary_rows, dataset_folder, "siatka.csv")
        save_table(fold_rows, dataset_folder, "foldy.csv")
    return summary_rows, fold_rows


def run_edrl_md_grid(dataset, folds, dataset_folder, config):
    """Siatka (α, R_MAX) dla zbioru; zapis po każdej parze."""
    summary_rows, fold_rows = load_grid_rows(dataset, dataset_folder, config)
    n_pairs = len(config.alphas) * len(config.max_rules_values)
    print(f"  EDRL-MD – siatka {n_pairs} par (α, R_MAX), każda {config.n_repeats}×CV-{config.n_folds},"
          f" N_TERM = {config.n_term}")
    pair_number = 0
    for alpha in config.alphas:
        for max_rules in config.max_rules_values:
            pair_number += 1
            if is_done(summary_rows, alpha, max_rules):
                continue
            model = make_edrl_md(alpha, max_rules, dataset, config.n_term)
            fold_errors, mean_error, std_error, pair_time = cross_validate_errors(model, dataset, folds, config)
            summary_rows.append({"alpha": alpha, "R_MAX": max_rules, "blad_sredni": mean_error,
                                 "blad_odchylenie": std_error, "czas_s": pair_time})
            fold_rows.extend(make_fold_rows(fold_errors, {"alpha": alpha, "R_MAX": max_rules}, config.n_folds))
            save_table(summary_rows, dataset_folder, "siatka.csv")
            save_table(fold_rows, dataset_folder, "foldy.csv")
            elapsed = time.perf_counter() - config.start_time
            print(f"    α = {alpha:<7} R_MAX = {max_rules:<3} błąd {mean_error:.3f} ± {std_error:.3f}   "
                  f"{format_duration(pair_time)}   [para {pair_number}/{n_pairs}, "
                  f"od startu {format_duration(elapsed)}]", flush=True)
    return summary_rows


def run_baselines(dataset, folds, dataset_folder, config):
    """Klasyfikatory porównawcze na tych samych foldach + ich reguły z całego zbioru."""
    summary_rows = []
    fold_rows = []
    rule_texts = []
    models = make_baseline_models(dataset.names, dataset.nominal_values, SEED)
    for name, model in models.items():
        fold_errors, mean_error, std_error, model_time = cross_validate_errors(model, dataset, folds, config)
        fold_rows.extend(make_fold_rows(fold_errors, {"klasyfikator": name}, config.n_folds))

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
    """Tekst porównania najlepszego EDRL-MD z wynikiem referencyjnym."""
    reference = REFERENCE_RESULTS[dataset_name]
    return (
        f"Zbiór: {dataset_name}   (punkt odniesienia: {reference['source']})\n"
        f"Najlepsza para EDRL-MD: α = {best['alpha']}, R_MAX = {int(best['R_MAX'])}\n\n"
        f"{'':<16} {'błąd':<18} {'reguły':<8} testy\n"
        f"{'nasz kod':<16} {best['blad_sredni']:.3f} ± {best['blad_odchylenie']:.3f}     {n_rules:<8} {n_tests}\n"
        f"{'referencyjny':<16} {reference['error']:.3f} ± {reference['std']:.3f}     "
        f"{reference['rules']:<8} {reference['tests']}\n"
    )


def summary_row(dataset_name, classifier, error, std, rules, tests):
    """Wiersz tabeli zbiorczej."""
    return {"zbior": dataset_name, "klasyfikator": classifier, "blad_sredni": error,
            "blad_odchylenie": std, "reguly": rules, "testy": tests}


def run_dataset(dataset_name, run_folder, config):
    """Cały eksperyment dla jednego zbioru; zwraca wiersze tabeli zbiorczej."""
    print("\n" + "#" * 79)
    print(f"# ZBIÓR: {dataset_name}")
    print("#" * 79)
    dataset = load_dataset(dataset_name)
    print(f"  {dataset.X.shape[0]} przykładów, {dataset.X.shape[1]} atrybutów")
    dataset_folder = os.path.join(run_folder, dataset_name)
    os.makedirs(dataset_folder, exist_ok=True)

    folds = RepeatedStratifiedKFold(n_splits=config.n_folds, n_repeats=config.n_repeats, random_state=SEED)

    print("  Klasyfikatory porównawcze (ustawienia domyślne):")
    baseline_rows = run_baselines(dataset, folds, dataset_folder, config)

    grid_rows = run_edrl_md_grid(dataset, folds, dataset_folder, config)
    best = find_best(grid_rows)
    best_model = make_edrl_md(best["alpha"], int(best["R_MAX"]), dataset, config.n_term).fit(dataset.X, dataset.y)
    n_rules, n_tests = best_model.complexity()
    save_text(best_model.describe_rules() + "\n", dataset_folder, "reguly_edrl_md.txt")

    comparison = compare_with_reference(dataset_name, best, n_rules, n_tests)
    print("\n" + comparison)
    print("  Reguły EDRL-MD (cały zbiór, najlepsza para):")
    print(best_model.describe_rules())
    save_text(comparison, dataset_folder, "porownanie_z_referencja.txt")

    reference = REFERENCE_RESULTS[dataset_name]
    rows = [
        summary_row(dataset_name, "EDRL-MD (referencyjny)", reference["error"], reference["std"],
                    reference["rules"], reference["tests"]),
        summary_row(dataset_name, "EDRL-MD (nasz kod)", best["blad_sredni"], best["blad_odchylenie"],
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
    config = make_config(QUICK_CHECK)
    if QUICK_CHECK:
        print("QUICK_CHECK = True – szybki test działania, wyniki nic nie znaczą!")
    run_folder = RESUME_FOLDER if RESUME_FOLDER is not None else create_run_folder("experiment_reference")
    save_settings({
        "DATASETS": DATASETS, "PREVIOUS_RESULTS": config.previous_results, "ALPHAS": config.alphas,
        "MAX_RULES_VALUES (R_MAX)": config.max_rules_values, "N_TERM": config.n_term,
        "N_REPEATS": config.n_repeats, "N_FOLDS": config.n_folds, "SEED": SEED,
        "QUICK_CHECK": QUICK_CHECK, "pozostałe parametry EDRL-MD": "edrl_md/settings.py (tabela 6.2)",
        "klasyfikatory porównawcze": "ustawienia domyślne (bez dostrajania)",
    }, run_folder)

    all_rows = []
    for dataset_name in DATASETS:
        all_rows.extend(run_dataset(dataset_name, run_folder, config))
        save_table(all_rows, run_folder, "podsumowanie.csv")

    print_summary(all_rows)
    print(f"\nWyniki zapisane w folderze: {run_folder}")
    print(f"Czas całego skryptu: {format_duration(time.perf_counter() - config.start_time)}")


if __name__ == "__main__":
    main()
