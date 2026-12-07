"""Opis wczytanego zbioru na ekranie: opis autora, klasy, kolumny i pierwsze przykłady."""

import numpy as np
import pandas as pd


def describe_dataset(dataset, n_examples=5, n_lines=12):
    """Wypisuje opis zbioru (Dataset)."""
    print("=" * 79)
    print(f"ZBIÓR: {dataset.name}")
    print("=" * 79)
    print_author_description(dataset.description, n_lines)
    print_classes(dataset.X, dataset.y, dataset.names)
    print_columns(dataset.X, dataset.names, dataset.nominal_values)
    print_examples(dataset.X, dataset.y, dataset.names, dataset.nominal_values, n_examples)


def print_author_description(description, n_lines):
    """Pierwsze n_lines linii opisu zbioru."""
    lines = description.splitlines()
    for line in lines[:n_lines]:
        print(line)
    if len(lines) > n_lines:
        print(f"... (pełny opis: {len(lines)} linii)")


def print_classes(X, y, names):
    """Liczba przykładów i atrybutów oraz liczebności klas."""
    print(f"\nPrzykładów: {len(X)}, atrybutów (kolumn niezależnych): {len(names)}")
    print("Kolumna zależna – klasy:")
    for label in sorted(set(y)):
        count = list(y).count(label)
        print(f"  {label}: {count} ({count / len(y):.0%})")


def print_columns(X, names, nominal_values):
    """Typ i zakres (albo wartości) każdej kolumny oraz liczba braków."""
    print("\nKolumny niezależne (atrybuty):")
    for i in range(len(names)):
        column = X[:, i]
        if nominal_values[i] is None:
            details = f"liczbowa, od {np.nanmin(column):g} do {np.nanmax(column):g}"
        else:
            details = f"nominalna, {len(nominal_values[i])} wartości: {nominal_values[i]}"

        line = f"  {i:>2}. {names[i]}: {details}"
        missing = int(np.isnan(column).sum())
        if missing > 0:
            line += f", braki: {missing}"
        print(line)


def print_examples(X, y, names, nominal_values, n_examples):
    """Pierwsze przykłady z wartościami nominalnymi zamienionymi na tekst."""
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
        table[f"przykład {number}"] = row

    print(f"\nPierwsze {len(table)} przykładów:")
    print(pd.DataFrame(table, index=names + ["KLASA"]).to_string())
    print()
