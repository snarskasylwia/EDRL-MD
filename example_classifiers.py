"""Quick comparison of classifiers (CV-10, N_TERM = 100, fixed α) on several datasets."""

import cProfile
import os
import pstats
import time

from sklearn.model_selection import StratifiedKFold, cross_validate
from baselines.models import make_baseline_models
from edrl_md import EDRLMDClassifier
from edrl_md.data import holdout_split, load_dataset
from edrl_md.data_summary import describe_dataset
from edrl_md.settings import SEED
from reporting import create_run_folder, save_settings, save_table, save_text

# Datasets from data/ (2 classes) and shuttle from UCI (7 classes, evaluated on a test set –
# edrl_md/data.py: TEST_SIZES). RIPPER here learns rules for one class only, so its shuttle
# result is not meaningful.
DATASETS = ["german", "heart-statlog", "diabetes", "shuttle"]
SHOW_DESCRIPTION = True
N_FOLDS = 10
PROFILE = True
PROFILE_TOP = 15

# Quick tool: fixed α and an earlier stop (the rest – edrl_md/settings.py).
ALPHA = 0.001
N_TERM = 100

# accuracy = correct / all; balanced accuracy = average of the accuracies of each class
# separately.
SCORING = ["accuracy", "balanced_accuracy"]


def build_models(names, nominal_values):
    """EDRL-MD and the baseline classifiers for one dataset."""
    models = {
        "EDRL-MD": EDRLMDClassifier(alpha=ALPHA, n_term=N_TERM, nominal_values=nominal_values,
                                    feature_names=names, random_state=SEED),
    }
    models.update(make_baseline_models(names, nominal_values, SEED))
    return models


def cross_validate_models(models, dataset):
    """CV-10 of each model (accuracy and balanced accuracy); returns (summary, per-fold results)."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    split = holdout_split(dataset, SEED)
    if split is not None:  # test set instead of cross-validation (shuttle); the deviation will be 0
        folds = split
        print(f"\nTest set: {len(split[0][1])} examples (instead of cross-validation)")

    print(f"\n{N_FOLDS}-fold cross-validation (mean ± standard deviation):")
    print(f"  {'Classifier':<25} {'accuracy':<17} {'balanced accuracy':<23} {'time'}")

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
                "classifier": name,
                "fold": fold + 1,
                "accuracy": accuracy[fold],
                "balanced_accuracy": balanced[fold],
                "fit_time_s": results["fit_time"][fold],
            })
        summary_rows.append({
            "classifier": name,
            "accuracy_mean": accuracy.mean(),
            "accuracy_std": accuracy.std(),
            "balanced_mean": balanced.mean(),
            "balanced_std": balanced.std(),
            "validation_time_s": model_time,
        })
    print("  accuracy = correctly classified / all; balanced accuracy = mean of the accuracies\n"
          "  of each class separately")
    return summary_rows, fold_rows


def run_dataset(dataset_name, run_folder, profiler):
    """Validation, EDRL-MD rules learned on the whole dataset, and saving the results of one dataset."""
    print("\n" + "#" * 79)
    print(f"# DATASET: {dataset_name}")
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
    print(f"\nEDRL-MD rules (whole dataset, training took {fit_time:.1f} s), in the order they are checked:")
    print(edrl_md_model.describe_rules(dataset.X, dataset.y))

    dataset_folder = os.path.join(run_folder, dataset_name)
    os.makedirs(dataset_folder, exist_ok=True)
    save_table(summary_rows, dataset_folder, "results_summary.csv")
    save_table(fold_rows, dataset_folder, "results_folds.csv")
    save_text(edrl_md_model.describe_rules(dataset.X, dataset.y) + "\n", dataset_folder, "rules_edrl_md.txt")


def main():
    start_time = time.perf_counter()
    run_folder = create_run_folder("example_classifiers")
    save_settings({"DATASETS": DATASETS, "N_FOLDS": N_FOLDS, "SEED": SEED, "ALPHA": ALPHA,
                   "N_TERM": N_TERM, "other EDRL-MD parameters": "edrl_md/settings.py (Table 6.2)"},
                  run_folder)

    profiler = cProfile.Profile()

    for dataset_name in DATASETS:
        run_dataset(dataset_name, run_folder, profiler)

    print(f"\nResults saved in: {run_folder}")

    total_time = time.perf_counter() - start_time
    print(f"\nTotal script time: {total_time:.1f} s (= {int(total_time // 60)} min {total_time % 60:.0f} s)")

    if PROFILE:
        print(f"\nPROFILE of EDRL-MD training – {PROFILE_TOP} functions with the longest cumulative time (cumtime):")
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(PROFILE_TOP)
        print("Columns: ncalls – number of calls, tottime – time in the function itself, cumtime – time including\n"
              "the called functions (so the calling functions are at the top), percall – time / ncalls.")


if __name__ == "__main__":
    main()
