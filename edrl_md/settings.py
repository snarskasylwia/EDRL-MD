"""Domyślne parametry EDRL-MD w jednym miejscu.

Wartości z tabeli 6.2 rozprawy doktorskiej dr hab. inż. Kwedlo (2003). Skrypty nadpisują u siebie tylko to,
co celowo zmieniają (np. krótszy N_TERM w szybkich testach).
"""

from dataclasses import dataclass

# Tabela 6.2
POPULATION_SIZE = 50
P_INSERT_REMOVE = 0.7
P_DROP = 0.05
P_CROSSOVER = 0.1
# None = 1/N, gdzie N to liczba kolumn zbioru
P_MUTATION = None
C_MAX = 2.0
TAU = 0.02
# stop: tyle pokoleń bez poprawy najlepszej oceny
N_TERM = 2000

# α i R_MAX dobiera się dla każdego zbioru; to wartości domyślne
ALPHA = 0.01
MAX_RULES = 10

SEED = 1


@dataclass
class EvolutionSettings:
    """Parametry jednej ewolucji (wspólny obiekt zamiast dziewięciu argumentów)."""

    population_size: int = POPULATION_SIZE
    max_rules: int = MAX_RULES
    alpha: float = ALPHA
    p_insert_remove: float = P_INSERT_REMOVE
    p_drop: float = P_DROP
    p_mutation: float | None = P_MUTATION
    p_crossover: float = P_CROSSOVER
    c_max: float = C_MAX
    n_term: int = N_TERM
