"""EDRL-MD evolution for one class (p. 57).

1. initial population (p. 65)                                    – create_initial_population
2. selection: linear scaling, roulette, elitist model (p. 73)    – linear_scaling, select, apply_elitism
3. one generation: operators in the order of Alg. 3.1 (p. 74)    – recombine (operators: operators.py)
4. evaluation (Eqs. 3.1, 3.3, 3.4) of all individuals in every generation, as in the dissertation
   (5.5.1, step 1: the master sends the whole population) – OpenMP kernel (openmp_counting.pyx) – evaluate
5. loop until no improvement for N_TERM generations (p. 75)      – evolve_rule_set
The loop skeleton comes from DEAP: Toolbox (steps 1–4 under fixed names – make_toolbox), Statistics
and Logbook (best and average fitness in every generation). The EDRL-MD operators and the population
are our own: DEAP has no such operators, and Numba does not work on DEAP individual objects.

POPULATION IN ARRAYS (S individuals, R = R_MAX rules per individual, N columns, V nominal values in total):
  lower[k, r, i], upper[k, r, i] – threshold numbers of the test on numeric column i (as Rule.lower/upper),
  flags[k, r, value_offset[i] + v] – whether value v of nominal column i is allowed (as Rule.flags),
  n_rules[k] – number of rules of individual k (rules 0 .. n_rules[k] − 1; further slots unused),
  scores[k] – fitness from the last evaluation,
  e_plus[k], e_minus[k] – example for InsertPositive (uncovered positive) and RemoveNegative
                          (covered negative), drawn at evaluation (−1: none).
Rule r of individual k is the "row" lower[k, r, :], upper[k, r, :], flags[k, r, :].

DRAWING e+ AND e− AT EVALUATION (dissertation 5.5.2): the data are split into as many equal blocks as
there are threads (as the parts of the slave processors in 5.5.1, step 0), and the kernel counts coverage
in each block. draw_example picks a block with probability proportional to its number of candidates,
then an example in the block – every candidate has the same chance, as in the operator definitions
(3.4.3–3.4.4). The drawn number t points to the t-th candidate in row order, so the result does not
depend on the split into blocks – the rules are the same for any number of threads.

Full coverage masks (individual × all examples) are not kept: copying them in selection would cost on
shuttle as much as the rest of the serial part. The operators only need the positives and the covered
negatives.

@njit functions are compiled by Numba on first use in each run (a few seconds); no disk cache, because
Numba does not notice changes in other files (e.g. operators.py).
Random numbers: Numba has its own generator (np.random inside @njit functions), seeded at the start of
the evolution (seed_random) – the same seed gives the same rules for any number of threads.

At the end the best individual becomes a RuleSet of Rule objects (to_rule_set), so pruning, rule order,
the default class and rule descriptions work on objects (rule.py, rule_set.py).
"""

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from deap import base, tools
from numba import njit

import edrl_md.openmp_counting as kernel
from edrl_md.operators import (crossover, drop_string, insert_positive, mutate,
                               remove_negative, rule_around_example)
from edrl_md.rule import Rule, build_attributes
from edrl_md.rule_set import RuleSet
from edrl_md.settings import EvolutionSettings

# Named tuples (Numba understands them): DataArrays – constant data of one evolution;
# Population – the population (changed in place).
DataArrays = namedtuple("DataArrays", ["X", "codes", "is_positive", "positive_numbers", "negative_numbers", "is_numeric",
                                 "n_thresholds", "thresholds", "n_values", "value_offset", "block_first_chunk",
                                 "chunk_start", "chunk_positives"])
Population = namedtuple("Population", ["lower", "upper", "flags", "n_rules", "scores", "e_plus", "e_minus"])


@dataclass
class EvolutionData:
    """Data of one evolution (one class): X, is_positive, column descriptions and the target class."""

    X: object
    is_positive: object
    attributes: list
    target_class: object


# A chunk of data has at most this many rows. The kernel counts e+ / e− candidates per chunk,
# so draw_example scans at most CHUNK_SIZE rows, not a whole block. With several threads smaller chunks are
# faster (measured on epyc). The chunk size does not change the result.
CHUNK_SIZE = 1024
CHUNK_SIZE_THREADS = 512   # when n_threads > 1


def split_rows(n_rows, n_blocks, chunk_size=CHUNK_SIZE):
    """Split of the rows into blocks (block b: b·N // n_blocks … (b + 1)·N // n_blocks − 1) and chunks.

    Returns (block_first_chunk, chunk_start), see make_data_arrays.
    Example: split_rows(10, 2, 3) -> ([0, 2, 4], [0, 3, 5, 8, 10])
    """
    chunk_start, block_first_chunk = [], []
    for b in range(n_blocks):
        block_first_chunk.append(len(chunk_start))
        chunk_start.extend(range(b * n_rows // n_blocks, (b + 1) * n_rows // n_blocks, chunk_size))
    block_first_chunk.append(len(chunk_start))
    chunk_start.append(n_rows)
    return np.array(block_first_chunk, dtype=np.intc), np.array(chunk_start, dtype=np.intc)


def make_codes(X, thresholds, n_thresholds, value_offset):
    """The data as codes for the kernel: codes[i, example] – the COLUMNS of the table as rows.

    Numeric column: position of the value among the thresholds – 2n when the value equals threshold n,
    2n + 1 when it lies between thresholds n and n + 1. Then "threshold a < value < threshold b" is exactly
    "2a < code < 2b". Nominal column: the value number. Missing value: the largest number of the type.
    Example: thresholds [-inf, 18, 54, +inf], duration [6, 48, 18, 60, missing] -> [1, 3, 2, 5, 65535]
    """
    codes = np.zeros((X.shape[1], X.shape[0]), dtype=np.int64)
    for i in range(X.shape[1]):
        known = ~np.isnan(X[:, i])
        values = X[known, i]
        if value_offset[i] >= 0:
            codes[i, known] = values.astype(np.int64)
        else:
            column_thresholds = thresholds[i, :n_thresholds[i]]
            position = np.searchsorted(column_thresholds, values, side="left")   # number of thresholds < value
            codes[i, known] = 2 * position - (column_thresholds[position] != values)
        codes[i, ~known] = -1
    dtype = np.uint16 if max(codes.max(), 2 * int(n_thresholds.max())) < np.iinfo(np.uint16).max else np.uint32
    return np.where(codes < 0, np.iinfo(dtype).max, codes).astype(dtype)


def make_data_arrays(data, n_blocks=1, chunk_size=CHUNK_SIZE):
    """Evolution data (EvolutionData) as arrays for Numba and the OpenMP kernel.

    thresholds[i, :] – thresholds of numeric column i (padded with +inf), n_thresholds[i] – their number
    (0 for nominal), n_values[i] – number of values of nominal column i (0 for numeric),
    value_offset[i] – where its flags start (−1 for numeric).
    Blocks and chunks: n_blocks equal blocks (as many as threads, 5.5.1, step 0), each cut into chunks of
    at most chunk_size rows: rows of chunk c are chunk_start[c] … chunk_start[c + 1] − 1, chunks of block b
    are block_first_chunk[b] … block_first_chunk[b + 1] − 1, chunk_positives[c] – positives in chunk c.
    """
    attributes = data.attributes
    n_columns = len(attributes)
    is_numeric = np.array([attribute.is_numeric() for attribute in attributes])
    n_thresholds = np.array([len(a.thresholds) if a.is_numeric() else 0 for a in attributes], dtype=np.int32)
    n_values = np.array([0 if a.is_numeric() else len(a.values) for a in attributes], dtype=np.int32)
    thresholds = np.full((n_columns, max(int(n_thresholds.max()), 1)), np.inf)
    for i in range(n_columns):
        if is_numeric[i]:
            thresholds[i, :n_thresholds[i]] = attributes[i].thresholds
    value_offset = np.full(n_columns, -1, dtype=np.intc)  # np.intc – C int, as in the kernel
    position = 0
    for i in range(n_columns):
        if not is_numeric[i]:
            value_offset[i] = position
            position += n_values[i]
    is_positive = np.asarray(data.is_positive, dtype=bool)
    block_first_chunk, chunk_start = split_rows(len(is_positive), n_blocks, chunk_size)
    chunk_positives = np.array([is_positive[chunk_start[c]:chunk_start[c + 1]].sum()
                                for c in range(len(chunk_start) - 1)], dtype=np.int64)
    X = np.ascontiguousarray(data.X, dtype=np.float64)
    return DataArrays(X=X, codes=make_codes(X, thresholds, n_thresholds, value_offset),
                   is_positive=is_positive.astype(np.uint8), positive_numbers=np.flatnonzero(is_positive),
                   negative_numbers=np.flatnonzero(~is_positive),
                   is_numeric=is_numeric, n_thresholds=n_thresholds, thresholds=thresholds,
                   n_values=n_values, value_offset=value_offset,
                   block_first_chunk=block_first_chunk, chunk_start=chunk_start,
                   chunk_positives=chunk_positives)


def new_population(data_arrays, size, max_rules):
    """Empty population: `size` individuals with at most `max_rules` rules each."""
    n_columns = len(data_arrays.is_numeric)
    n_flags = max(int(data_arrays.n_values.sum()), 1)
    return Population(lower=np.zeros((size, max_rules, n_columns), dtype=np.int32),
                      upper=np.zeros((size, max_rules, n_columns), dtype=np.int32),
                      flags=np.ones((size, max_rules, n_flags), dtype=np.uint8),
                      n_rules=np.zeros(size, dtype=np.int32),
                      scores=np.full(size, -np.inf), e_plus=np.full(size, -1, dtype=np.int64),
                      e_minus=np.full(size, -1, dtype=np.int64))


@njit
def seed_random(seed):
    """Seed of the Numba generator (separate from the numpy generator of plain Python)."""
    np.random.seed(seed)


@njit
def recombine(population, data_arrays, p_insert_remove, p_drop, p_mutation, p_crossover, max_rules):
    """Alg. 3.1 (p. 74): InsertPositive/RemoveNegative, DropString, mutation – for each individual in turn;
    then crossover of randomly paired individuals."""
    size = len(population.n_rules)
    for k in range(size):
        if np.random.random() < p_insert_remove:
            if np.random.random() < 0.5:
                insert_positive(population, data_arrays, k, max_rules)
            else:
                remove_negative(population, data_arrays, k)
        if np.random.random() < p_drop:
            drop_string(population, k)
        mutate(population, data_arrays, k, p_mutation)
    pool = np.empty(size, dtype=np.int64)
    n_pool = 0
    for k in range(size):
        if np.random.random() < p_crossover:
            pool[n_pool] = k
            n_pool += 1
    pool = np.random.permutation(pool[:n_pool])
    for pair in range(0, n_pool - 1, 2):
        crossover(population, data_arrays, pool[pair], pool[pair + 1])


@njit
def create_initial_population(population, data_arrays):
    """Initial population (p. 65): each individual = one rule around a random positive example."""
    for k in range(len(population.n_rules)):
        number = data_arrays.positive_numbers[np.random.randint(0, len(data_arrays.positive_numbers))]
        rule_around_example(population, data_arrays, k, 0, data_arrays.X[number])
        population.n_rules[k] = 1


@njit(inline="always")
def copy_individual(source, source_k, target, target_k):
    """Copy of an individual together with its fitness and drawn e+, e−."""
    target.lower[target_k] = source.lower[source_k]
    target.upper[target_k] = source.upper[source_k]
    target.flags[target_k] = source.flags[source_k]
    target.n_rules[target_k] = source.n_rules[source_k]
    target.scores[target_k] = source.scores[source_k]
    target.e_plus[target_k] = source.e_plus[source_k]
    target.e_minus[target_k] = source.e_minus[source_k]


@njit
def linear_scaling(scores, c_max):
    """Linear scaling of the fitness values (Eqs. 2.4–2.7)."""
    average = scores.mean()
    best = scores.max()
    worst = scores.min()
    if best == average:
        return scores.copy()
    if c_max <= 1:
        return np.full(len(scores), average)
    lowest_allowed = (c_max * average - best) / (c_max - 1)
    if worst > lowest_allowed:
        a = (c_max - 1) * average / (best - average)
        b = average * (best - c_max * average) / (best - average)
    else:
        a = average / (average - worst)
        b = -worst * average / (average - worst)
    return np.maximum(a * scores + b, 0.0)


@njit
def select(source, target, c_max):
    """Roulette on linearly scaled fitness; the drawn individuals are copied to `target`."""
    scaled = linear_scaling(source.scores, c_max)
    size = len(scaled)
    total = scaled.sum()
    if total > 0:
        cumulative = np.cumsum(scaled / total)
    else:
        cumulative = np.cumsum(np.full(size, 1.0 / size))
    for target_k in range(size):
        number = np.searchsorted(cumulative, np.random.random(), side="right")
        copy_individual(source, min(number, size - 1), target, target_k)


@njit
def apply_elitism(population, elite):
    """Elitist model (p. 73): if the new generation is worse than the best so far, the best returns
    to a random place."""
    if population.scores.max() >= elite.scores[0]:
        return
    copy_individual(elite, 0, population, np.random.randint(0, len(population.n_rules)))


def update_elite(population, elite):
    """Memory of the best individual (like DEAP HallOfFame(1)): the first best, only on a strictly better fitness."""
    best = int(np.argmax(population.scores))
    if population.scores[best] > elite.scores[0]:
        copy_individual(population, best, elite, 0)


@njit
def flatten_population(population, data_arrays):
    """Rules of all individuals in arrays for the kernel (openmp_counting.pyx).

    All rules lie one after another; the rules of individual k are set_start[k] .. set_start[k + 1] − 1.
    The tests of rule r are rows test_start[r] .. test_start[r + 1] − 1 of the array tests – only the columns
    on which the rule really has a test:
      tests[t] = [column number, 2 · lower threshold number, 2 · upper threshold number]   (codes: make_codes).
    In a nominal column the thresholds are not used (0); the allowed values are in allowed[r, :].
    """
    n_columns = len(data_arrays.is_numeric)
    size = len(population.n_rules)
    set_start = np.zeros(size + 1, dtype=np.intc)
    for k in range(size):
        set_start[k + 1] = set_start[k] + population.n_rules[k]
    n_rules = set_start[-1]
    test_start = np.zeros(n_rules + 1, dtype=np.intc)
    tests = np.zeros((n_rules * n_columns, 3), dtype=np.intc)
    allowed = np.ones((n_rules, population.flags.shape[2]), dtype=np.uint8)
    row = 0
    n_tests = 0
    for k in range(size):
        lower, upper, flags = population.lower[k], population.upper[k], population.flags[k]   # rules of individual k
        for r in range(population.n_rules[k]):
            for i in range(n_columns):
                if data_arrays.is_numeric[i]:
                    if lower[r, i] > 0 or upper[r, i] < data_arrays.n_thresholds[i] - 1:
                        tests[n_tests, 0] = i
                        tests[n_tests, 1] = 2 * lower[r, i]
                        tests[n_tests, 2] = 2 * upper[r, i]
                        n_tests += 1
                else:
                    start = data_arrays.value_offset[i]
                    has_test = False
                    for v in range(start, start + data_arrays.n_values[i]):
                        allowed[row, v] = flags[r, v]
                        if flags[r, v] == 0:
                            has_test = True
                    if has_test:
                        tests[n_tests, 0] = i
                        n_tests += 1
            row += 1
            test_start[row] = n_tests
    return set_start, test_start, tests, allowed


@njit(inline="always")
def complexity_weight(population, data_arrays, k):
    """Sum of the test weights of an individual (Eq. 3.3): nominal 1, two-sided 1, one-sided 0.5.

    The tests are checked directly on the arrays: calling has_test for every rule and column cost
    about 90% of the function time.
    """
    lower, upper, flags = population.lower[k], population.upper[k], population.flags[k]
    total = 0.0
    for r in range(population.n_rules[k]):
        for i in range(len(data_arrays.is_numeric)):
            if data_arrays.is_numeric[i]:
                has_lower = lower[r, i] > 0
                has_upper = upper[r, i] < data_arrays.n_thresholds[i] - 1
                if has_lower and has_upper:
                    total += 1.0
                elif has_lower or has_upper:
                    total += 0.5
            else:
                start = data_arrays.value_offset[i]
                if flags[r, start:start + data_arrays.n_values[i]].min() == 0:   # some value not allowed
                    total += 1.0
    return total


@njit(inline="always")
def draw_example(data_arrays, masks, counts, s, column, n_candidates, want_positive):
    """Random example among the n_candidates candidates of rule set s (each with the same chance); −1 if none.

    Candidate: an uncovered positive (e+) or a covered negative (e−). First a chunk – with probability
    proportional to its number of candidates – then an example in the chunk. This is the same example as
    "the t-th candidate in row order", so the result does not depend on the split into blocks and chunks.
    Candidates in chunk c come from the kernel counters counts[c, column] (column = 2·s – pos, 2·s + 1 – neg).
    """
    if n_candidates == 0:
        return -1
    chosen = np.random.randint(0, n_candidates)
    # Candidate = example with first[i] > second[i] (1 > 0): positive and uncovered, or covered and negative.
    if want_positive:
        first, second = data_arrays.is_positive, masks[s]
    else:
        first, second = masks[s], data_arrays.is_positive
    for c in range(len(data_arrays.chunk_start) - 1):
        if want_positive:   # uncovered positives in the chunk = positives of the chunk − covered positives
            in_chunk = data_arrays.chunk_positives[c] - counts[c, column]
        else:
            in_chunk = counts[c, column]
        if chosen >= in_chunk:
            chosen -= in_chunk
            continue
        # In the chunk: first the number of candidates in every 64 rows (a loop without "if" – the processor
        # counts them all at once), then row by row only in the 64 rows that hold the drawn candidate.
        end = data_arrays.chunk_start[c + 1]
        for start in range(data_arrays.chunk_start[c], end, 64):
            stop = min(start + 64, end)
            in_part = 0
            for i in range(start, stop):
                in_part += first[i] > second[i]
            if chosen >= in_part:
                chosen -= in_part
                continue
            for i in range(start, stop):
                if first[i] > second[i]:
                    if chosen == 0:
                        return i
                    chosen -= 1
    return -1


@njit
def store_scores(population, data_arrays, pos_counts, neg_counts, masks, counts, alpha, all_positive, all_negative):
    """Fitness f = Pr − α·Compl of each individual (5.5.1, step 5) + drawn e+ and e− (5.5.2)."""
    n_columns = len(data_arrays.is_numeric)
    for k in range(len(population.n_rules)):
        accuracy = (pos_counts[k] + all_negative - neg_counts[k]) / (all_positive + all_negative)
        complexity = complexity_weight(population, data_arrays, k) / n_columns + 1
        population.scores[k] = accuracy - alpha * complexity
        population.e_plus[k] = draw_example(data_arrays, masks, counts, k, 2 * k, all_positive - pos_counts[k], True)
        population.e_minus[k] = draw_example(data_arrays, masks, counts, k, 2 * k + 1, neg_counts[k], False)


def count_population(population, data_arrays, n_threads, masks=None):
    """OpenMP kernel for the whole population: (pos, neg, masks, chunk counters) – see openmp_counting.pyx."""
    set_start, test_start, tests, allowed = flatten_population(population, data_arrays)
    return kernel.count_pos_neg(data_arrays.codes, data_arrays.is_positive, data_arrays.value_offset, set_start, test_start,
                                tests, allowed, data_arrays.block_first_chunk, data_arrays.chunk_start, n_threads, masks)


def evaluate(population, data_arrays, alpha, n_threads, masks=None):
    """Evaluation of all individuals – one OpenMP kernel call per generation (5.5.1).

    masks – array for the coverage masks, reused in every generation (evolve_rule_set);
    None = a new array.
    """
    pos_counts, neg_counts, masks, counts = count_population(population, data_arrays, n_threads, masks)
    all_positive = len(data_arrays.positive_numbers)
    store_scores(population, data_arrays, pos_counts, neg_counts, masks, counts, alpha,
                 all_positive, len(data_arrays.X) - all_positive)


def to_rule_set(population, data_arrays, k, attributes, target_class):
    """Individual k as a RuleSet of Rule objects (for pruning, rule descriptions, predict)."""
    rules = []
    nominal_columns = [i for i in range(len(attributes)) if not data_arrays.is_numeric[i]]
    for r in range(int(population.n_rules[k])):
        lower, upper, flags = [], [], []
        for i in range(len(attributes)):
            if data_arrays.is_numeric[i]:
                lower.append(int(population.lower[k, r, i]))
                upper.append(int(population.upper[k, r, i]))
                flags.append(None)
            else:
                start = data_arrays.value_offset[i]
                lower.append(None)
                upper.append(None)
                flags.append([bool(f) for f in population.flags[k, r, start:start + data_arrays.n_values[i]]])
        rules.append(Rule(attributes, target_class, lower, upper, flags, nominal_columns))
    return RuleSet(rules, target_class)


def to_population(rule_sets, data_arrays, max_rules):
    """List of RuleSet -> population in arrays (for tests: an individual built from Rule objects)."""
    population = new_population(data_arrays, len(rule_sets), max_rules)
    for k, rule_set in enumerate(rule_sets):
        population.n_rules[k] = len(rule_set.rules)
        for r, rule in enumerate(rule_set.rules):
            for i in range(len(data_arrays.is_numeric)):
                if data_arrays.is_numeric[i]:
                    population.lower[k, r, i] = rule.lower[i]
                    population.upper[k, r, i] = rule.upper[i]
                else:
                    start = data_arrays.value_offset[i]
                    population.flags[k, r, start:start + data_arrays.n_values[i]] = rule.flags[i]
    return population


def make_toolbox(data_arrays, settings, masks):
    """Steps of the evolutionary algorithm (pp. 73–75) in a DEAP Toolbox, under fixed names.

    register stores each function together with its constant arguments (data, settings), so the loop
    passes only the population, e.g. toolbox.select(population, spare).
    """
    p_mutation = settings.p_mutation if settings.p_mutation is not None else 1 / len(data_arrays.is_numeric)
    toolbox = base.Toolbox()
    toolbox.register("population", new_population, data_arrays, max_rules=settings.max_rules)
    toolbox.register("initialize", create_initial_population, data_arrays=data_arrays)
    toolbox.register("evaluate", evaluate, data_arrays=data_arrays, alpha=settings.alpha, n_threads=settings.n_threads,
                     masks=masks)
    toolbox.register("select", select, c_max=settings.c_max)
    toolbox.register("recombine", recombine, data_arrays=data_arrays, p_insert_remove=settings.p_insert_remove,
                     p_drop=settings.p_drop, p_mutation=p_mutation, p_crossover=settings.p_crossover,
                     max_rules=settings.max_rules)
    toolbox.register("elitism", apply_elitism)
    toolbox.register("update_elite", update_elite)
    return toolbox


def make_statistics():
    """DEAP Statistics: best and average fitness of the population – one logbook row per generation.

    compile gets a list with one array ([population.scores]), so np.max and np.mean work on the whole array.
    """
    statistics = tools.Statistics()
    statistics.register("best", np.max)
    statistics.register("average", np.mean)
    return statistics


def evolve_rule_set(data, settings, seed, verbose=False):
    """Evolution for one class (pp. 73–75): stops after N_TERM generations without improvement of the best.

    data – EvolutionData, settings – EvolutionSettings, seed – seed of the Numba generator.
    Returns (best RuleSet, DEAP logbook with the best and average fitness of every generation).
    """
    # As many data blocks as threads.
    data_arrays = make_data_arrays(data, settings.n_threads, CHUNK_SIZE if settings.n_threads == 1 else CHUNK_SIZE_THREADS)
    size = settings.population_size
    # One mask array for the whole evolution – no memory allocation in every generation.
    masks = np.empty((size, len(data_arrays.X)), dtype=np.uint8)
    toolbox = make_toolbox(data_arrays, settings, masks)
    statistics = make_statistics()
    population = toolbox.population(size)
    spare = toolbox.population(size)   # second population: selection copies into it
    elite = toolbox.population(1)      # best so far (fitness −inf at the start)

    seed_random(seed)
    toolbox.initialize(population)
    toolbox.evaluate(population)
    toolbox.update_elite(population, elite)
    logbook = tools.Logbook()
    logbook.header = ["generation", "best", "average"]
    logbook.record(generation=0, **statistics.compile([population.scores]))

    best_score = elite.scores[0]
    generations_without_improvement = 0
    generation = 0
    while generations_without_improvement < settings.n_term:
        generation += 1
        toolbox.select(population, spare)
        population, spare = spare, population   # the new generation is the "spare" population
        toolbox.recombine(population)
        toolbox.evaluate(population)
        toolbox.elitism(population, elite)
        toolbox.update_elite(population, elite)
        logbook.record(generation=generation, **statistics.compile([population.scores]))
        if verbose:
            print(logbook.stream)
        if elite.scores[0] > best_score:
            best_score = elite.scores[0]
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1
    return to_rule_set(elite, data_arrays, 0, data.attributes, data.target_class), logbook


def warm_up():
    """Short evolution on 5 credit-g customers, before time measurements (Numba compilation, a few seconds)."""
    X = np.array([[6, 1], [48, 1], [12, 2], [24, 0], [60, 2]], dtype=float)
    is_positive = np.array([True, False, True, False, True])
    attributes = build_attributes(X, ["duration", "purpose"], [None, ["new car", "radio/tv", "education"]],
                                  is_positive)
    evolve_rule_set(EvolutionData(X, is_positive, attributes, "good"), EvolutionSettings(population_size=4, n_term=2),
                    seed=0)
