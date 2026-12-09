# EDRL-MD w Pythonie

Implementacja algorytmu EDRL-MD – ewolucyjnej indukcji reguł decyzyjnych – w interfejsie
scikit-learn (`fit` / `predict`), wraz z odtworzeniem eksperymentu z rozprawy doktorskiej dr hab. inż. Kwedlo (2003)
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

Domyślne parametry (tabela 6.2 rozprawy) są w `edrl_md/settings.py`.

## Skrypty

| Skrypt | Co robi | Czas |
|---|---|---|
| `experiment_reference.py` | odtworzenie eksperymentu z rozprawy: dobór α i R_MAX, 10×CV-10, N_TERM = 2000, klasyfikatory porównawcze na tych samych foldach, porównanie z wynikami z rozprawy | kilka–kilkanaście godzin na zbiór |
| `example_classifiers.py` | szybkie porównanie klasyfikatorów (CV-10, N_TERM = 100) | kilka minut |
| `example_evolution.py` | ewolucja krok po kroku: operatory, selekcja, model elitarny, przycinanie | ok. minuty |

Wyniki zapisują się w `results/<data_godzina>_<skrypt>/` (CSV dla Excela i pliki tekstowe).
Zbioru diabetes nie ma w repozytorium – patrz „Dane”.

## Testy

```bash
python -m pytest
```

35 testów jednostkowych (kilka sekund; test zbioru diabetes jest pomijany, gdy brak pliku): reguły i pokrycie, ocena f, operatory, skalowanie i ruletka,
powtarzalność przy tym samym ziarnie, a także zgodność zbiorów w `data/` z rozprawą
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

## Licencja

Kod: licencja MIT – patrz plik `LICENSE`.

Dane w `data/`: CC BY 4.0, zgodnie z UCI Machine Learning Repository (szczegóły w sekcji „Dane”).
