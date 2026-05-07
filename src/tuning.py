# src/tuning.py
# ============================================================
# AIW-PSO and Genetic Algorithm hyperparameter tuning
# ============================================================

import numpy as np
import random
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from deap import base, creator, tools, algorithms

from config import (
    RANDOM_STATE,
    GA_POPULATION, GA_GENERATIONS, GA_CROSSOVER, GA_MUTATION,
    PSO_PARTICLES, PSO_ITERATIONS,
    PSO_W_MAX, PSO_W_MIN, PSO_C1, PSO_C2,
)


# ============================================================
# AIW-PSO — tunes GBM
# ============================================================
class Particle:
    def __init__(self, bounds):
        self.position   = np.array([
            np.random.uniform(b[0], b[1]) for b in bounds])
        self.velocity   = np.zeros(len(bounds))
        self.best_pos   = self.position.copy()
        self.best_score = -np.inf
        self.score      = -np.inf


def aiwpso_tune(X_train, y_train):
    """AIW-PSO to tune GBM. Returns best params dict."""
    bounds = [
        (100, 600),   # n_estimators
        (0.01, 0.2),  # learning_rate
        (3, 8),       # max_depth
        (0.6, 1.0),   # subsample
    ]

    particles         = [Particle(bounds) for _ in range(PSO_PARTICLES)]
    global_best_pos   = None
    global_best_score = -np.inf
    skf = StratifiedKFold(n_splits=3, shuffle=True,
                          random_state=RANDOM_STATE)

    def evaluate(pos):
        model = GradientBoostingClassifier(
            n_estimators  = int(pos[0]),
            learning_rate = float(pos[1]),
            max_depth     = int(pos[2]),
            subsample     = float(pos[3]),
            random_state  = RANDOM_STATE
        )
        return cross_val_score(
            model, X_train, y_train,
            cv=skf, scoring="accuracy").mean()

    print("  AIW-PSO tuning GBM...")
    for iteration in range(PSO_ITERATIONS):
        w = PSO_W_MAX - (PSO_W_MAX - PSO_W_MIN) * \
            (iteration / PSO_ITERATIONS)

        for p in particles:
            p.score = evaluate(p.position)
            if p.score > p.best_score:
                p.best_score = p.score
                p.best_pos   = p.position.copy()
            if p.score > global_best_score:
                global_best_score = p.score
                global_best_pos   = p.position.copy()

        for p in particles:
            r1 = np.random.random(len(bounds))
            r2 = np.random.random(len(bounds))
            p.velocity = (
                w * p.velocity
                + PSO_C1 * r1 * (p.best_pos    - p.position)
                + PSO_C2 * r2 * (global_best_pos - p.position)
            )
            p.position = np.clip(
                p.position + p.velocity,
                [b[0] for b in bounds],
                [b[1] for b in bounds]
            )

        print(f"    Iter {iteration+1:2d}/{PSO_ITERATIONS}"
              f" | Best Acc = {global_best_score:.4f}")

    best_params = {
        "n_estimators"  : int(global_best_pos[0]),
        "learning_rate" : round(float(global_best_pos[1]), 4),
        "max_depth"     : int(global_best_pos[2]),
        "subsample"     : round(float(global_best_pos[3]), 4),
        "random_state"  : RANDOM_STATE,
    }
    print(f"  ✅ PSO Best Params : {best_params}")
    print(f"  ✅ PSO Best Acc    : {global_best_score:.4f}")
    return best_params


# ============================================================
# Genetic Algorithm — tunes XGBoost
# ============================================================
def ga_tune(X_train, y_train):
    """Genetic Algorithm to tune XGBoost. Returns best params dict."""
    import xgboost as xgb

    GENE_BOUNDS = [
        (100, 600),   # n_estimators
        (0.01, 0.2),  # learning_rate
        (3, 8),       # max_depth
        (0.6, 1.0),   # subsample
        (0.6, 1.0),   # colsample_bytree
    ]

    skf = StratifiedKFold(n_splits=3, shuffle=True,
                          random_state=RANDOM_STATE)

    def evaluate_individual(individual):
        model = xgb.XGBClassifier(
            n_estimators     = int(max(100, min(600, individual[0]))),
            learning_rate    = float(max(0.01, min(0.3, individual[1]))),
            max_depth        = int(max(3, min(8, individual[2]))),
            subsample        = float(max(0.6, min(1.0, individual[3]))),
            colsample_bytree = float(max(0.6, min(1.0, individual[4]))),
            eval_metric      = "logloss",
            random_state     = RANDOM_STATE,
        )
        return (cross_val_score(
            model, X_train, y_train,
            cv=skf, scoring="accuracy").mean(),)

    # DEAP setup
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list,
                       fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    def random_gene(i):
        b = GENE_BOUNDS[i]
        return random.uniform(b[0], b[1])

    toolbox.register("individual", tools.initCycle,
                     creator.Individual,
                     [lambda i=i: random_gene(i)
                      for i in range(len(GENE_BOUNDS))], n=1)
    toolbox.register("population", tools.initRepeat,
                     list, toolbox.individual)
    toolbox.register("evaluate",   evaluate_individual)
    toolbox.register("mate",       tools.cxBlend, alpha=0.5)
    toolbox.register("mutate",     tools.mutGaussian,
                     mu=0, sigma=0.1, indpb=0.2)
    toolbox.register("select",     tools.selTournament, tournsize=3)

    print("  GA tuning XGBoost...")
    population = toolbox.population(n=GA_POPULATION)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)

    population, _ = algorithms.eaSimple(
        population, toolbox,
        cxpb=GA_CROSSOVER, mutpb=GA_MUTATION,
        ngen=GA_GENERATIONS, stats=stats, verbose=False)

    best_ind = tools.selBest(population, 1)[0]
    best_params = {
        "n_estimators"     : int(max(100, min(600, best_ind[0]))),
        "learning_rate"    : round(float(max(0.01, min(0.3, best_ind[1]))), 4),
        "max_depth"        : int(max(3, min(8, best_ind[2]))),
        "subsample"        : round(float(max(0.6, min(1.0, best_ind[3]))), 4),
        "colsample_bytree" : round(float(max(0.6, min(1.0, best_ind[4]))), 4),
        "eval_metric"      : "logloss",
        "random_state"     : RANDOM_STATE,
    }
    best_score = best_ind.fitness.values[0]
    print(f"  ✅ GA Best Params : {best_params}")
    print(f"  ✅ GA Best Acc    : {best_score:.4f}")
    return best_params
