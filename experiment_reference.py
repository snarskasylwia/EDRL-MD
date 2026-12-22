"""Reproduction of the experiment from the doctoral dissertation of W. Kwedlo (2003, Ch. 6) on several datasets, with all classifiers.

For each dataset:
  1. baseline classifiers – 10×CV-10, library default settings,
  2. EDRL-MD – a grid of (α, R_MAX), each pair 10×CV-10 on the same splits; the pair with
     the lowest error is chosen; complexity from a model trained on the whole dataset,
  3. rules of the models trained on the whole dataset and comparison with the dissertation.
Exception – datasets in edrl_md/data.py: TEST_SIZES (shuttle): as in the dissertation (p. 126),
one training/test split instead of 10×CV-10; rules and complexity from the training part, and
the (α, R_MAX) pairs run in parallel (each is a single fit).
Results: results/<date_time>_experiment_reference/.

EDRL-MD parameters – edrl_md/settings.py (Table 6.2), N_TERM = 2000. The exact α and R_MAX
values and the fold splits of the dissertation are not known, so the results may differ
within random variation.
"""

import os
import time

import numpy as np
from dataclasses import replace
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from baselines.models import make_baseline_models
from edrl_md import EDRLMDClassifier
from edrl_md.data import SKIP_MAJORITY_CLASS, TEST_SIZES, holdout_split, load_dataset
from edrl_md.settings import N_TERM, SEED
from reporting import create_run_folder, save_settings, save_table, save_text

# Datasets of Ch. 6 in the same versions (files in data/).
DATASETS = ["heart-statlog", "diabetes", "german", "shuttle"]

# EDRL-MD results from the doctoral dissertation of W. Kwedlo (2003) – experiments without a cost matrix.
REFERENCE_RESULTS = {
    "german": {"error": 0.256, "std": 0.015, "rules": 3, "tests": 8, "source": "Tab. 6.6–6.7, pp. 117–118"},
    "heart-statlog": {"error": 0.203, "std": 0.015, "rules": 4, "tests": 9, "source": "Tab. 6.11–6.12, p. 120"},
    "diabetes": {"error": 0.243, "std": 0.007, "rules": 2, "tests": 4, "source": "Tab. 6.15–6.16, pp. 121–122"},
    # shuttle – test-set error (0.021%); the dissertation gives no standard deviation (nan).
    "shuttle": {"error": 0.00021, "std": float("nan"), "rules": 8, "tests": 22,
                "source": "Tab. 6.25–6.26, pp. 126–127, test set"},
}

# Tuning grid: α from 0.1, each next divided by 10; R_MAX – a few values.
ALPHAS = [0.1, 0.01, 0.001, 0.0001]
MAX_RULES_VALUES = [2, 5, 10]

# Stratified 10×CV-10; N_JOBS = -1 – all cores.
N_REPEATS = 10
N_FOLDS = 10
N_JOBS = -1


def decimals(error):
    """Decimal places for printing an error: 3, or 5 for very small errors (shuttle, e.g. 0.00021)."""
    return 5 if error < 0.01 else 3


def errors_per_repeat(fold_errors, n_repeats, n_folds):
    """Mean error of each CV repetition (the folds of consecutive repetitions follow each other)."""
    means = []
    for repeat in range(n_repeats):
        start = repeat * n_folds
        means.append(np.mean(fold_errors[start:start + n_folds]))
    return means


def cross_validate_errors(model, dataset, folds):
    """10×CV-10 of a model; returns (fold errors, mean error, standard deviation across repetitions, time)."""
    model_start = time.perf_counter()
    results = cross_validate(model, dataset.X, dataset.y, cv=folds, scoring="accuracy", n_jobs=N_JOBS)
    model_time = time.perf_counter() - model_start
    fold_errors = 1 - results["test_score"]
    if len(fold_errors) == 1:  # fixed test set (shuttle): one result, no standard deviation
        return fold_errors, fold_errors[0], float("nan"), model_time
    repeat_errors = errors_per_repeat(fold_errors, N_REPEATS, N_FOLDS)
    return fold_errors, np.mean(repeat_errors), np.std(repeat_errors), model_time


def make_fold_rows(fold_errors, labels, n_folds):
    """Rows of folds.csv: model labels + repetition, fold, error."""
    rows = []
    for number, error in enumerate(fold_errors):
        row = dict(labels)
        row["repetition"] = number // n_folds + 1
        row["fold"] = number % n_folds + 1
        row["error"] = error
        rows.append(row)
    return rows


def format_duration(seconds):
    """Seconds -> "X h Y min"."""
    hours = int(seconds // 3600)
    minutes = int(seconds % 3600 // 60)
    return f"{hours} h {minutes} min"


def make_edrl_md(alpha, max_rules, dataset, n_term):
    """EDRL-MD with default parameters and the given pair (α, R_MAX)."""
    return EDRLMDClassifier(alpha=alpha, max_rules=max_rules, n_term=n_term,
                            skip_majority_class=dataset.name in SKIP_MAJORITY_CLASS,
                            nominal_values=dataset.nominal_values, feature_names=dataset.names,
                            random_state=SEED)


def find_best(summary_rows):
    """The grid row with the lowest mean error (tie – the first one)."""
    best = summary_rows[0]
    for row in summary_rows:
        if row["error_mean"] < best["error_mean"]:
            best = row
    return best


def run_edrl_md_grid(dataset, folds, dataset_folder, start_time):
    """The (α, R_MAX) grid for a dataset; results saved after each pair."""
    summary_rows = []
    fold_rows = []
    pairs = [(alpha, max_rules) for alpha in ALPHAS for max_rules in MAX_RULES_VALUES]
    n_pairs = len(pairs)
    holdout = isinstance(folds, list)  # a split from holdout_split (fixed test set, e.g. shuttle)
    evaluation = "test set" if holdout else f"{N_REPEATS}×CV-{N_FOLDS}"
    print(f"  EDRL-MD – grid of {n_pairs} pairs (α, R_MAX), each: {evaluation}, N_TERM = {N_TERM}")
    if holdout:
        # One fit per pair, so the pairs themselves run in parallel; results arrive in order.
        results = Parallel(n_jobs=N_JOBS, return_as="generator")(
            delayed(cross_validate_errors)(make_edrl_md(alpha, max_rules, dataset, N_TERM), dataset, folds)
            for alpha, max_rules in pairs)
    else:
        results = (cross_validate_errors(make_edrl_md(alpha, max_rules, dataset, N_TERM), dataset, folds)
                   for alpha, max_rules in pairs)
    for pair_number, ((alpha, max_rules), result) in enumerate(zip(pairs, results), start=1):
        fold_errors, mean_error, std_error, pair_time = result
        summary_rows.append({"alpha": alpha, "R_MAX": max_rules, "error_mean": mean_error,
                             "error_std": std_error, "time_s": pair_time})
        fold_rows.extend(make_fold_rows(fold_errors, {"alpha": alpha, "R_MAX": max_rules}, N_FOLDS))
        save_table(summary_rows, dataset_folder, "grid.csv")
        save_table(fold_rows, dataset_folder, "folds.csv")
        elapsed = time.perf_counter() - start_time
        d = decimals(mean_error)
        print(f"    α = {alpha:<7} R_MAX = {max_rules:<3} error {mean_error:.{d}f} ± {std_error:.{d}f}   "
              f"{format_duration(pair_time)}   [pair {pair_number}/{n_pairs}, "
              f"since start {format_duration(elapsed)}]", flush=True)
    return summary_rows


def run_baselines(dataset, folds, dataset_folder, train):
    """Baseline classifiers on the same folds + their rules learned on train (whole dataset or training part)."""
    summary_rows = []
    fold_rows = []
    rule_texts = []
    models = make_baseline_models(dataset.names, dataset.nominal_values, SEED)
    for name, model in models.items():
        fold_errors, mean_error, std_error, model_time = cross_validate_errors(model, dataset, folds)
        fold_rows.extend(make_fold_rows(fold_errors, {"classifier": name}, N_FOLDS))

        model.fit(train.X, train.y)
        n_rules, n_tests = model.complexity()
        if model.describe_rules() != "":
            rule_texts.append(f"===== {name} =====\n{model.describe_rules()}\n")

        summary_rows.append({"classifier": name, "error_mean": mean_error, "error_std": std_error,
                             "rules": n_rules, "tests": n_tests, "time_s": model_time})
        d = decimals(mean_error)
        print(f"    {name:<25} error {mean_error:.{d}f} ± {std_error:.{d}f}")

    save_table(summary_rows, dataset_folder, "baselines.csv")
    save_table(fold_rows, dataset_folder, "baselines_folds.csv")
    save_text("\n".join(rule_texts), dataset_folder, "rules_baselines.txt")
    return summary_rows


def compare_with_reference(dataset_name, best, n_rules, n_tests):
    """Text comparing the best EDRL-MD with the result from the doctoral dissertation of W. Kwedlo (2003)."""
    reference = REFERENCE_RESULTS[dataset_name]
    d = decimals(reference["error"])
    return (
        f"Dataset: {dataset_name}   (doctoral dissertation of W. Kwedlo, 2003: {reference['source']})\n"
        f"Best EDRL-MD pair: α = {best['alpha']}, R_MAX = {int(best['R_MAX'])}\n\n"
        f"{'':<16} {'error':<18} {'rules':<8} tests\n"
        f"{'this code':<16} {best['error_mean']:.{d}f} ± {best['error_std']:.{d}f}     {n_rules:<8} {n_tests}\n"
        f"{'dissertation':<16} {reference['error']:.{d}f} ± {reference['std']:.{d}f}     "
        f"{reference['rules']:<8} {reference['tests']}\n"
    )


def summary_row(dataset_name, classifier, error, std, rules, tests):
    """A row of the summary table."""
    return {"dataset": dataset_name, "classifier": classifier, "error_mean": error,
            "error_std": std, "rules": rules, "tests": tests}


def run_dataset(dataset_name, run_folder, start_time):
    """The whole experiment for one dataset; returns the rows of the summary table."""
    print("\n" + "#" * 79)
    print(f"# DATASET: {dataset_name}")
    print("#" * 79)
    dataset = load_dataset(dataset_name)
    print(f"  {dataset.X.shape[0]} examples, {dataset.X.shape[1]} attributes")
    dataset_folder = os.path.join(run_folder, dataset_name)
    os.makedirs(dataset_folder, exist_ok=True)

    folds = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    train = dataset  # data for learning the rules and measuring complexity
    split = holdout_split(dataset)
    if split is not None:
        # Test set instead of 10×CV-10 (shuttle); rules from the training part, as in the dissertation (p. 145).
        folds = split
        train_rows = split[0][0]
        train = replace(dataset, X=dataset.X[train_rows], y=dataset.y[train_rows])
        print(f"  Test set: {len(split[0][1])} examples, training part: {len(train_rows)}")

    print("  Baseline classifiers (default settings):")
    baseline_rows = run_baselines(dataset, folds, dataset_folder, train)

    grid_rows = run_edrl_md_grid(dataset, folds, dataset_folder, start_time)
    best = find_best(grid_rows)
    best_model = make_edrl_md(best["alpha"], best["R_MAX"], dataset, N_TERM).fit(train.X, train.y)
    n_rules, n_tests = best_model.complexity()
    save_text(best_model.describe_rules(train.X, train.y) + "\n", dataset_folder, "rules_edrl_md.txt")

    comparison = compare_with_reference(dataset_name, best, n_rules, n_tests)
    print("\n" + comparison)
    print("  EDRL-MD rules (whole dataset, or the training part for a test set; best pair):")
    print(best_model.describe_rules(train.X, train.y))
    save_text(comparison, dataset_folder, "comparison_with_dissertation.txt")

    reference = REFERENCE_RESULTS[dataset_name]
    rows = [
        summary_row(dataset_name, "EDRL-MD (dissertation, W. Kwedlo)", reference["error"], reference["std"],
                    reference["rules"], reference["tests"]),
        summary_row(dataset_name, "EDRL-MD (this code)", best["error_mean"], best["error_std"],
                    n_rules, n_tests),
    ]
    for row in baseline_rows:
        rows.append(summary_row(dataset_name, row["classifier"], row["error_mean"], row["error_std"],
                                row["rules"], row["tests"]))
    return rows


def print_summary(all_rows):
    """Summary table: accuracy ± standard deviation."""
    print("\n" + "=" * 79)
    print("SUMMARY – accuracy (= 1 − error), 10×CV-10 (shuttle: test set)")
    print("=" * 79)
    for row in all_rows:
        accuracy = 1 - row["error_mean"]
        d = decimals(row["error_mean"])
        print(f"  {row['dataset']:<15} {row['classifier']:<25} {accuracy:.{d}f} ± {row['error_std']:.{d}f}")


def main():
    start_time = time.perf_counter()
    run_folder = create_run_folder("experiment_reference")
    save_settings({
        "DATASETS": DATASETS, "ALPHAS": ALPHAS, "MAX_RULES_VALUES (R_MAX)": MAX_RULES_VALUES,
        "N_TERM": N_TERM, "N_REPEATS": N_REPEATS, "N_FOLDS": N_FOLDS, "SEED": SEED,
        "test set instead of 10×CV-10 (number of test examples)": TEST_SIZES,
        "other EDRL-MD parameters": "edrl_md/settings.py (Table 6.2)",
        "baseline classifiers": "default settings (no tuning)",
    }, run_folder)

    all_rows = []
    for dataset_name in DATASETS:
        all_rows.extend(run_dataset(dataset_name, run_folder, start_time))
        save_table(all_rows, run_folder, "summary.csv")

    print_summary(all_rows)
    print(f"\nResults saved in: {run_folder}")
    print(f"Total script time: {format_duration(time.perf_counter() - start_time)}")


if __name__ == "__main__":
    main()
