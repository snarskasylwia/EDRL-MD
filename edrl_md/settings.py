"""Default EDRL-MD parameters in one place.

Values from Table 6.2 of the doctoral dissertation of W. Kwedlo (2003). Scripts override only what
they change on purpose (e.g. a shorter N_TERM in quick runs).
"""

from dataclasses import dataclass

# Table 6.2
POPULATION_SIZE = 50
P_INSERT_REMOVE = 0.7
P_DROP = 0.05
P_CROSSOVER = 0.1
# None = 1/N, where N is the number of columns of the dataset
P_MUTATION = None
C_MAX = 2.0
TAU = 0.02
# stop: this many generations without improvement of the best fitness
N_TERM = 2000

# α and R_MAX are tuned per dataset; these are the defaults
ALPHA = 0.01
MAX_RULES = 10

SEED = 1

# OpenMP threads for evaluating the individuals (kernel openmp_counting.pyx)
N_THREADS = 1


@dataclass
class EvolutionSettings:
    """Parameters of one evolution (one object instead of nine arguments)."""

    population_size: int = POPULATION_SIZE
    max_rules: int = MAX_RULES
    alpha: float = ALPHA
    p_insert_remove: float = P_INSERT_REMOVE
    p_drop: float = P_DROP
    p_mutation: float | None = P_MUTATION
    p_crossover: float = P_CROSSOVER
    c_max: float = C_MAX
    n_term: int = N_TERM
    n_threads: int = N_THREADS
