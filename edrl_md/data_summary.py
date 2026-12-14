"""On-screen summary of a loaded dataset: author's description, classes, columns and first examples."""

import numpy as np
import pandas as pd


def describe_dataset(dataset, n_examples=5, n_lines=12):
    """Prints the summary of a dataset (Dataset)."""
    print("=" * 79)
    print(f"DATASET: {dataset.name}")
    print("=" * 79)
    print_author_description(dataset.description, n_lines)
    print_classes(dataset.X, dataset.y, dataset.names)
    print_columns(dataset.X, dataset.names, dataset.nominal_values)
    print_examples(dataset.X, dataset.y, dataset.names, dataset.nominal_values, n_examples)


def print_author_description(description, n_lines):
    """The first n_lines lines of the dataset description."""
    lines = description.splitlines()
    for line in lines[:n_lines]:
        print(line)
    if len(lines) > n_lines:
        print(f"... (full description: {len(lines)} lines)")


def print_classes(X, y, names):
    """Number of examples and attributes, and class counts."""
    print(f"\nExamples: {len(X)}, attributes (independent columns): {len(names)}")
    print("Dependent column – classes:")
    for label in sorted(set(y)):
        count = list(y).count(label)
        print(f"  {label}: {count} ({count / len(y):.0%})")


def print_columns(X, names, nominal_values):
    """Type and range (or values) of each column, and the number of missing values."""
    print("\nIndependent columns (attributes):")
    for i in range(len(names)):
        column = X[:, i]
        if nominal_values[i] is None:
            details = f"numeric, from {np.nanmin(column):g} to {np.nanmax(column):g}"
        else:
            details = f"nominal, {len(nominal_values[i])} values: {nominal_values[i]}"

        line = f"  {i:>2}. {names[i]}: {details}"
        missing = int(np.isnan(column).sum())
        if missing > 0:
            line += f", missing: {missing}"
        print(line)


def print_examples(X, y, names, nominal_values, n_examples):
    """The first examples, with nominal values turned into text."""
    table = {}
    for number in range(min(n_examples, len(X))):
        row = []
        for i in range(len(names)):
            value = X[number, i]
            if np.isnan(value):
                row.append("?")
            elif nominal_values[i] is None:
                row.append(f"{value:g}")
            else:
                row.append(nominal_values[i][int(value)])
        row.append(y[number])
        table[f"example {number}"] = row

    print(f"\nFirst {len(table)} examples:")
    print(pd.DataFrame(table, index=names + ["CLASS"]).to_string())
    print()
