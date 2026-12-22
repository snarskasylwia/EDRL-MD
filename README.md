# EDRL-MD in Python

A Python implementation of EDRL-MD – evolutionary induction of decision rules with multivariate
discretization – from the doctoral dissertation of W. Kwedlo (2003). The original
system was written in C++; this implementation is in Python and follows the scikit-learn
interface (`fit` / `predict`). As in Chapter 5 of the dissertation, the fitness evaluation is
parallel: the training set is split into parts evaluated by separate threads (OpenMP kernel in
Cython); the rules are the same for any number of threads. The repository also reproduces the
experiment from the dissertation and compares EDRL-MD with other rule-based classifiers (CART,
RIPPER, FIGS).

The project is part of research on federated learning of decision rules.

## Installation

```bash
pip install -r requirements.txt
python setup.py build_ext --inplace
```

The second line builds the OpenMP kernel (`edrl_md/openmp_counting.pyx`) – once, and after every
change of that file. On macOS install OpenMP first: `brew install libomp`. On Linux gcc supports
OpenMP out of the box; the kernel is built with `-march=native`, so on a cluster build it on the node
that computes (`python setup.py build_ext --inplace --force`).

Requires Python 3.10+.

## Usage

```python
from edrl_md import EDRLMDClassifier
from edrl_md.data import load_dataset

dataset = load_dataset("heart-statlog")
model = EDRLMDClassifier(alpha=0.01, max_rules=2, n_term=2000,
                         nominal_values=dataset.nominal_values, feature_names=dataset.names,
                         n_threads=4, random_state=1)
model.fit(dataset.X, dataset.y)
print(model.describe_rules())
print(model.complexity())   # (number of rules, number of tests)
```

Default parameters (Table 6.2 of the dissertation) are in `edrl_md/settings.py`. `n_threads` – number of
OpenMP threads for the fitness evaluation (default 1); `skip_majority_class=True` – no rules for the most
frequent class, which becomes the default class (p. 77 of the dissertation; used for shuttle).

## Using your own data

`EDRLMDClassifier` takes the data in the following form:

| Argument | Format |
|---|---|
| `X` | 2-D numeric array (examples × columns), `float`. A missing value is `NaN`. |
| `y` | class labels, one per example (any values, e.g. strings); two or more classes. |
| `nominal_values` | one entry per column: `None` for a numeric column, or the list of category names for a nominal column. A nominal column in `X` holds the category number: `0` = first name on the list, `1` = second, … |
| `feature_names` | column names used in the rule descriptions (optional; default `x0`, `x1`, …). |

Column types are not guessed: a column is nominal only if `nominal_values` says so.

Example – numeric `duration` and nominal `purpose`:

```python
import numpy as np
from edrl_md import EDRLMDClassifier

X = np.array([[6, 1], [48, 1], [12, 2], [24, 0], [60, np.nan]])   # purpose: 1 = "radio/tv"
y = ["good", "bad", "good", "bad", "good"]
model = EDRLMDClassifier(nominal_values=[None, ["new car", "radio/tv", "education"]],
                         feature_names=["duration", "purpose"], n_term=100, random_state=1)
model.fit(X, y)
```

Ready-made converters in `edrl_md/data.py`:

- **pandas table** – `prepare_features(table)` returns `X`, `names` and `nominal_values`;
  numeric columns stay numeric, all other columns become nominal, missing values become `NaN`.
- **ARFF file** – `load_arff(path)` (the last column is the class; `%` comments become the
  dataset description). A file saved as `data/<name>.arff` is loaded by `load_dataset("<name>")`.

The baseline classifiers (`baselines/`) take the same arguments. RIPPER and FIGS support
only two classes.

## Scripts

| Script | What it does | Time |
|---|---|---|
| `experiment_reference.py` | reproduction of the experiment from the dissertation: tuning of α and R_MAX, 10×CV-10, N_TERM = 2000, baseline classifiers on the same folds, comparison with the results of the dissertation | several to over a dozen hours per dataset |
| `example_classifiers.py` | quick comparison of the classifiers (CV-10, N_TERM = 100) | a few minutes |

Results are saved in `results/<date_time>_<script>/` (CSV files for Excel and text files).
The diabetes dataset is not included in the repository – see "Data".

## Validation against the dissertation

**Data.** The tests in `tests/test_data.py` check that the rules listed in Appendix A of the
dissertation cover exactly the same numbers of positive and negative examples on the files in
`data/` as reported there. This confirms that the datasets are the same versions, with the same
encoding of attributes.

**Accuracy and complexity.** `experiment_reference.py` with N_TERM = 2000 and stratified
10×CV-10; for each dataset the pair (α, R_MAX) with the best mean accuracy is chosen from a grid
of α ∈ {0.1, 0.01, 0.001, 0.0001} and R_MAX ∈ {2, 5, 10}. Accuracy = 1 − classification error;
"rules / tests" – complexity of the model trained on the whole dataset with the chosen pair.

| Dataset | Chosen α, R_MAX | Accuracy – this implementation | Accuracy – dissertation | Rules / tests – this implementation | Rules / tests – dissertation |
|---|---|---|---|---|---|
| heart-statlog | 0.01, 2 | 0.782 ± 0.014 | 0.797 ± 0.015 (Tab. 6.11–6.12) | 4 / 13 | 4 / 9 |
| diabetes | 0.1, 10 | 0.762 ± 0.007 | 0.757 ± 0.007 (Tab. 6.15–6.16) | 2 / 4 | 2 / 4 |
| german | 0.1, 2 | 0.734 ± 0.008 | 0.744 ± 0.015 (Tab. 6.6–6.7) | 2 / 7 | 3 / 8 |

The differences are within about one standard deviation. The exact α and R_MAX values and the
fold splits used in the dissertation are not known, so the results can differ by random
variation. On diabetes the learned rules are almost identical to those in the dissertation:
the first rule is the same (glucose > 127.5 ∧ BMI > 29.95), the second differs in one threshold.
A full run of `experiment_reference.py` for the three datasets took about 23 h on a laptop.

## Tests

```bash
python -m pytest
```

About 55 unit tests (a few seconds; the tests of datasets that are not in `data/` are skipped): rules
and coverage, fitness f, operators, scaling and roulette, the OpenMP kernel (the same results for any
number of threads), reproducibility with the same seed, and agreement of the datasets in `data/` with
the dissertation (see "Validation against the dissertation"). The tests need the built kernel.

## Structure

```
edrl_md/        the algorithm: rule, rule set, operators (Numba), evolution (DEAP loop skeleton),
                OpenMP kernel for the fitness evaluation (Cython), classifier, data
baselines/      baseline classifiers: random, CART, RIPPER, FIGS
data/           german (numeric version), heart-statlog and shuttle datasets (ARFF)
tests/          unit tests (pytest)
setup.py        build of the OpenMP kernel
reporting.py    saving results to results/
```

## Data

| File | Dataset | Source |
|---|---|---|
| `german.arff` | Statlog (German Credit Data), numeric version: 1000 × 24 | UCI Machine Learning Repository, data author: H. Hofmann |
| `heart-statlog.arff` | Statlog (Heart): 270 × 13 | UCI Machine Learning Repository |
| `shuttle.arff` | Statlog (Shuttle): 58,000 × 9, 7 classes | UCI Machine Learning Repository, data: J. Catlett, NASA |

Each dataset is described in the comments at the top of its ARFF file. All three datasets are
available in the UCI Machine Learning Repository under the CC BY 4.0 license:

- Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5NC77 (file `german.data-numeric`)
- Statlog (Heart) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57303
- Statlog (Shuttle) [Dataset]. UCI Machine Learning Repository.
  https://archive.ics.uci.edu/dataset/148/statlog+shuttle (files `shuttle.trn` and `shuttle.tst`)

**diabetes (Pima Indians Diabetes, 768 × 8)** – a dataset of the National Institute of Diabetes
and Digestive and Kidney Diseases with an unspecified license, therefore not included.
Without `data/diabetes.arff` the scripts download it automatically from OpenML (`diabetes`,
version 1). Alternatively, save the `diabetes.arff` file from the Weka distribution there
(the same version: classes `tested_positive` / `tested_negative`).

**shuttle** – `data/shuttle.arff` joins the UCI files `shuttle.trn` (43,500 training examples) and
`shuttle.tst` (14,500 test examples) in this order. As in the dissertation, it is evaluated on this
original test set instead of cross-validation (`edrl_md/data.py`: `TEST_SIZES`, `holdout_split`), and
there are no rules for the most frequent class 1, which is the default class (Appendix A.11;
`SKIP_MAJORITY_CLASS`).

## Reference

Kwedlo, W. (2003). *Algorytmy ewolucyjne jako narzędzia pozyskiwania wiedzy z baz danych*
[Evolutionary algorithms as tools for knowledge discovery in databases] [Doctoral dissertation,
Białystok University of Technology].

## License

Code: MIT license – see `LICENSE`.

Data in `data/`: CC BY 4.0, as in the UCI Machine Learning Repository (details in "Data").
