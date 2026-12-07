# EDRL-MD w Pythonie

Implementacja algorytmu EDRL-MD – ewolucyjnej indukcji reguł decyzyjnych – w interfejsie
scikit-learn (`fit` / `predict`), wraz z odtworzeniem eksperymentu referencyjnego [1]
i porównaniem z innymi klasyfikatorami regułowymi (CART, RIPPER, FIGS).

Projekt jest częścią badań nad federacyjnym uczeniem reguł decyzyjnych.

## Instalacja

```bash
pip install -r requirements.txt
```

Wymagany Python 3.10+.

## Użycie

```python
from edrl_md import EDRLMDClassifier
from edrl_md.data import load_dataset

dataset = load_dataset("heart-statlog")
model = EDRLMDClassifier(alpha=0.01, max_rules=2, n_term=2000,
                         nominal_values=dataset.nominal_values, feature_names=dataset.names,
                         random_state=1)
model.fit(dataset.X, dataset.y)
print(model.describe_rules())
print(model.complexity())   # (liczba reguł, liczba testów)
```

Domyślne parametry (tabela 6.2 w [1]) są w `edrl_md/settings.py`.

## Skrypty

| Skrypt | Co robi | Czas |
|---|---|---|
| `experiment_reference.py` | odtworzenie eksperymentu z rozdz. 6 w [1]: dobór α i R_MAX, 10×CV-10, N_TERM = 2000, klasyfikatory porównawcze na tych samych foldach, porównanie z wynikami referencyjnymi | kilka–kilkanaście godzin na zbiór |
| `example_classifiers.py` | szybkie porównanie klasyfikatorów (CV-10, N_TERM = 100) | kilka minut |
| `example_evolution.py` | ewolucja krok po kroku: operatory, selekcja, model elitarny, przycinanie | ok. minuty |

Wyniki zapisują się w `results/<data_godzina>_<skrypt>/` (CSV dla Excela i pliki tekstowe).
Zbioru diabetes nie ma w repozytorium – patrz „Dane”.

## Wyniki

Trafność (= 1 − błąd), 10×CV-10, średnia ± odchylenie standardowe; w nawiasie liczba reguł / testów.

| Zbiór | EDRL-MD (ten kod) | EDRL-MD [1] |
|---|---|---|
| german | 0.734 ± 0.008 (2 / 7) | 0.744 ± 0.015 (3 / 8) |
| heart-statlog | 0.782 ± 0.014 (4 / 13) | 0.797 ± 0.015 (4 / 9) |
| diabetes | 0.762 ± 0.007 (2 / 4) | 0.757 ± 0.007 (2 / 4) |

Dokładne wartości α i R_MAX oraz podziały na foldy z [1] nie są znane, więc różnice rzędu
jednego odchylenia standardowego są oczekiwane.

## Testy

```bash
python -m pytest
```

34 testy jednostkowe (kilka sekund; test zbioru diabetes jest pomijany, gdy brak pliku): reguły i pokrycie, ocena f, operatory, skalowanie i ruletka,
powtarzalność przy tym samym ziarnie, a także zgodność zbiorów w `data/` z [1]
(reguły z Dodatku A dają na tych danych dokładnie te same liczby pokrytych przykładów).

## Struktura

```
edrl_md/        algorytm: reguła, zbiór reguł, operatory, ewolucja (DEAP), klasyfikator, dane
baselines/      klasyfikatory porównawcze: losowy, CART, RIPPER, FIGS
data/           zbiory german (wersja liczbowa) i heart-statlog (ARFF)
tests/          testy jednostkowe (pytest)
reporting.py    zapis wyników do results/
```

## Dane

| Plik | Zbiór | Źródło |
|---|---|---|
| `german.arff` | Statlog (German Credit Data), wersja liczbowa: 1000 × 24 | UCI Machine Learning Repository, autor danych: H. Hofmann |
| `heart-statlog.arff` | Statlog (Heart): 270 × 13 | UCI Machine Learning Repository |

Opis każdego zbioru jest w komentarzach na początku pliku ARFF. Oba zbiory są udostępnione
w UCI Machine Learning Repository na licencji CC BY 4.0:

- Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5NC77 (plik `german.data-numeric`)
- Statlog (Heart) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57303

**diabetes (Pima Indians Diabetes, 768 × 8)** – zbiór National Institute of Diabetes and
Digestive and Kidney Diseases o nieokreślonej licencji, dlatego nie jest dołączony.
Bez pliku `data/diabetes.arff` skrypty pobierają go automatycznie z OpenML
(`diabetes`, wersja 1). Można też zapisać tam plik `diabetes.arff` z pakietu Weka
(ta sama wersja: klasy `tested_positive` / `tested_negative`).

## Punkt odniesienia

Numery wzorów, algorytmów i tabel w komentarzach kodu odnoszą się do:

[1] *(uzupełnić: autor, tytuł, wydawca, rok)*

## Licencja

Kod: licencja MIT – patrz plik `LICENSE`.

Dane w `data/`: CC BY 4.0, zgodnie z UCI Machine Learning Repository (szczegóły w sekcji „Dane”).
