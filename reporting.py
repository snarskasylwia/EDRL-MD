"""Zapis wyników uruchomienia do folderu results/ (CSV dla Excela i pliki tekstowe)."""

import os
import time

import pandas as pd

RESULTS_FOLDER = "results"


def create_run_folder(script_name):
    """Tworzy results/<data_godzina>_<script_name> i zwraca jego ścieżkę."""
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    folder = os.path.join(RESULTS_FOLDER, f"{stamp}_{script_name}")
    os.makedirs(folder, exist_ok=True)
    return folder


def save_table(rows, folder, file_name):
    """Lista słowników -> CSV (separator ;, przecinek dziesiętny, UTF-8 z BOM – otwiera się w Excelu)."""
    path = os.path.join(folder, file_name)
    table = pd.DataFrame(rows)
    table = table.round(4)
    table.to_csv(path, sep=";", decimal=",", index=False, encoding="utf-8-sig")
    return path


def save_text(text, folder, file_name):
    """Zapisuje tekst do pliku."""
    path = os.path.join(folder, file_name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def save_settings(settings, folder):
    """Zapisuje parametry uruchomienia do ustawienia.txt."""
    lines = []
    for name, value in settings.items():
        lines.append(f"{name} = {value}")
    return save_text("\n".join(lines) + "\n", folder, "ustawienia.txt")
