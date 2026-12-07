"""Szybkie porównanie klasyfikatorów (CV-10, N_TERM = 100, stałe α) na kilku zbiorach + test Friedmana.

Narzędzie robocze (kilka minut). Pełne odtworzenie eksperymentu referencyjnego – experiment_reference.py.
"""

import cProfile
import os
import pstats
import time
import warnings

QUIET_WARNING = "Unable to find acceptable character detection dependency"
warnings.filterwarnings("ignore", message=QUIET_WARNING)
os.environ["PYTHONWARNINGS"] = "ignore:" + QUIET_WARNING

import pandas as pd
from scipy.stats import friedmanchisquare
from sklearn.model_selection import StratifiedKFold, cross_validate
from baselines.models import make_baseline_models
from edrl_md import EDRLMDClassifier
from edrl_md.data import load_dataset
from edrl_md.data_summary import describe_dataset
from edrl_md.settings import SEED
from reporting import create_run_folder, save_settings, save_table, save_text

# Zbiory z data/; wszystkie mają 2 klasy (RIPPER i FIGS obsługują tylko 2).
DATASETS = ["german", "heart-statlog", "diabetes"]
SHOW_DESCRIPTION = True
N_FOLDS = 10
PROFILE = True
PROFILE_TOP = 15

# Szybkie narzędzie: stałe α i krótszy stop (reszta – edrl_md/settings.py).
ALPHA = 0.001
N_TERM = 100

SCORING = ["accuracy", "balanced_accuracy"]


def build_models(names, nominal_values):
    """EDRL-MD i klasyfikatory porównawcze dla jednego zbioru."""
    models = {
        "EDRL-MD": EDRLMDClassifier(alpha=ALPHA, n_term=N_TERM, nominal_values=nominal_values,
                                    feature_names=names, random_state=SEED),
    }
    models.update(make_baseline_models(names, nominal_values, SEED))
    return models


def cross_validate_models(models, dataset):
    """CV-10 każdego modelu (trafność i trafność zbalansowana); zwraca (podsumowanie, wyniki foldów)."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    print(f"\nWalidacja krzyżowa {N_FOLDS}-krotna (średnia ± odchylenie standardowe):")
    print(f"  {'Klasyfikator':<25} {'trafność':<17} {'trafność zbalansowana':<23} {'czas'}")

    summary_rows = []
    fold_rows = []
    for name, model in models.items():
        model_start = time.perf_counter()
        results = cross_validate(model, dataset.X, dataset.y, cv=folds, scoring=SCORING, n_jobs=-1)
        model_time = time.perf_counter() - model_start

        accuracy = results["test_accuracy"]
        balanced = results["test_balanced_accuracy"]
        print(
            f"  {name:<25} {accuracy.mean():.3f} ± {accuracy.std():.3f}"
            f"    {balanced.mean():.3f} ± {balanced.std():.3f}        {model_time:.1f} s"
        )

        for fold in range(len(accuracy)):
            fold_rows.append({
                "klasyfikator": name,
                "fold": fold + 1,
                "trafnosc": accuracy[fold],
                "trafnosc_zbalansowana": balanced[fold],
                "czas_uczenia_s": results["fit_time"][fold],
            })
        summary_rows.append({
            "klasyfikator": name,
            "trafnosc_srednia": accuracy.mean(),
            "trafnosc_odchylenie": accuracy.std(),
            "zbalansowana_srednia": balanced.mean(),
            "zbalansowana_odchylenie": balanced.std(),
            "czas_walidacji_s": model_time,
        })
    return summary_rows, fold_rows


def friedman_test(results_by_dataset, measure):
    """Rangi metod na każdym zbiorze, średnie rangi i p testu Friedmana dla jednej miary."""
    table_rows = {}
    for dataset, summary_rows in results_by_dataset.items():
        values = {}
        for row in summary_rows:
            values[row["klasyfikator"]] = row[measure]
        table_rows[dataset] = values
    table = pd.DataFrame.from_dict(table_rows, orient="index")

    ranks = table.rank(axis=1, ascending=False)

    columns = []
    for name in table.columns:
        columns.append(table[name])
    statistic, p = friedmanchisquare(*columns)

    rank_rows = []
    for name in table.columns:
        row = {"klasyfikator": name}
        for dataset in table.index:
            row[dataset] = ranks.loc[dataset, name]
        row["srednia_ranga"] = ranks[name].mean()
        rank_rows.append(row)
    rank_rows = sorted(rank_rows, key=get_average_rank)
    return rank_rows, p


def get_average_rank(row):
    """Klucz sortowania: średnia ranga."""
    return row["srednia_ranga"]


def run_dataset(dataset_name, run_folder, profiler):
    """Walidacja, reguły EDRL-MD z całego zbioru i zapis wyników jednego zbioru."""
    print("\n" + "#" * 79)
    print(f"# ZBIÓR: {dataset_name}")
    print("#" * 79)

    dataset = load_dataset(dataset_name)
    if SHOW_DESCRIPTION:
        describe_dataset(dataset)

    models = build_models(dataset.names, dataset.nominal_values)
    summary_rows, fold_rows = cross_validate_models(models, dataset)

    if PROFILE:
        profiler.enable()
    fit_start = time.perf_counter()
    edrl_md_model = models["EDRL-MD"].fit(dataset.X, dataset.y)
    fit_time = time.perf_counter() - fit_start
    if PROFILE:
        profiler.disable()
    print(f"\nReguły EDRL-MD (cały zbiór, uczenie trwało {fit_time:.1f} s), w kolejności sprawdzania:")
    print(edrl_md_model.describe_rules())

    dataset_folder = os.path.join(run_folder, dataset_name)
    os.makedirs(dataset_folder, exist_ok=True)
    save_table(summary_rows, dataset_folder, "wyniki_podsumowanie.csv")
    save_table(fold_rows, dataset_folder, "wyniki_foldy.csv")
    save_text(edrl_md_model.describe_rules() + "\n", dataset_folder, "reguly_edrl_md.txt")
    return summary_rows


def run_friedman(results_by_dataset, run_folder):
    """Test Friedmana dla obu miar; wypisuje i zapisuje rangi."""
    print("\n" + "#" * 79)
    print(f"# TEST FRIEDMANA – {len(results_by_dataset)} zbiory: {', '.join(results_by_dataset)}")
    print("#" * 79)
    for measure, label in [("zbalansowana_srednia", "trafność zbalansowana"), ("trafnosc_srednia", "trafność")]:
        rank_rows, p = friedman_test(results_by_dataset, measure)
        print(f"\n{label} – średnie rangi (1 = najlepsza), p = {p:.4f}:")
        for row in rank_rows:
            print(f"  {row['klasyfikator']:<25} {row['srednia_ranga']:.2f}")
        if p < 0.05:
            print("  -> różnice ISTOTNE statystycznie (p < 0.05)")
        else:
            print("  -> różnice NIEistotne (p ≥ 0.05) – mogą być przypadkowe")
        save_table(rank_rows, run_folder, f"friedman_{measure}.csv")
        save_text(f"p = {p}\n", run_folder, f"friedman_{measure}_p.txt")


def main():
    start_time = time.perf_counter()
    run_folder = create_run_folder("example_classifiers")
    save_settings({"DATASETS": DATASETS, "N_FOLDS": N_FOLDS, "SEED": SEED, "ALPHA": ALPHA,
                   "N_TERM": N_TERM, "pozostałe parametry EDRL-MD": "edrl_md/settings.py (tabela 6.2)"},
                  run_folder)

    profiler = cProfile.Profile()

    results_by_dataset = {}
    for dataset_name in DATASETS:
        results_by_dataset[dataset_name] = run_dataset(dataset_name, run_folder, profiler)

    run_friedman(results_by_dataset, run_folder)
    print(f"\nWyniki zapisane w folderze: {run_folder}")

    total_time = time.perf_counter() - start_time
    print(f"\nCzas całego skryptu: {total_time:.1f} s (= {int(total_time // 60)} min {total_time % 60:.0f} s)")

    if PROFILE:
        print(f"\nPROFIL uczenia EDRL-MD – {PROFILE_TOP} funkcji z najdłuższym czasem łącznym (cumtime):")
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(PROFILE_TOP)


if __name__ == "__main__":
    main()
