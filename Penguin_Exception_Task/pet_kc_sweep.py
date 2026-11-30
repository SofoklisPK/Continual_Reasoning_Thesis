# -*- coding: utf-8 -*-
"""
PET KC seed expansion sweep — E-PET-1.

Reproduces PET_Knowledge_Completion_v2.ipynb with deterministic seeding
across N=21 seeds. The original notebook used int(time.time()) as its seed,
making results non-reproducible. Fixes: random.seed() added so
random.sample() rehearsal draws are deterministic.

Run from Penguin_Exception_Task/:
    python pet_kc_sweep.py
    python pet_kc_sweep.py --no-wandb
    python pet_kc_sweep.py --seeds 21
"""

import argparse
import csv
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

try:
    import ltn
except ImportError:
    sys.exit("ltn not found — activate the poetry venv first.")

ltn.device = torch.device("cpu")

# ---------------------------------------------------------------------------
# Constants — verbatim from PET_Knowledge_Completion_v2.ipynb config dict
# ---------------------------------------------------------------------------

EMBEDDING_SIZE = 16
NUM_BIRDS      = 1000
NUM_PENGUINS   = 10
NUM_COWS       = 500
NUM_OSTRICHES  = 10
LAYER_SIZES    = (16, 16, 8, 1)
LEARNING_RATE  = 0.001
EPOCHS_S1      = 500    # notebook: epochs_per_stage - 500  (1000 - 500)
EPOCHS_S23     = 1000   # stages 2 and 3

# worldly-cherry-18 in PET_Knowledge_Completion_v2 W&B: test_penguins_fly ≈ 0.998
# IMPORTANT: the original run used torch.manual_seed(seed) AFTER entity init (at MLP
# init time), so MLP weights started at position 0. This script seeds torch before
# entity init, so MLP weights come from a different position. The bimodal failure may
# therefore not manifest under this seed — the YES/NO report in output reflects this.
KNOWN_FAILURE_SEED = 1676893389

DEFAULT_SEEDS = [
    42, 123, 456, 789, 1337, 2024, 31415, 99, 7777, 12345,
    111, 222, 333, 444, 555, 666, 777, 888, 999, 1000,
    KNOWN_FAILURE_SEED,   # seed 21 — must reproduce the known bimodal failure
]

# ---------------------------------------------------------------------------
# Rules — verbatim from notebook cell 11
# ---------------------------------------------------------------------------

RULES = {
    "norm_birds_are_birds":          "Forall(var_norm_birds, Bird(var_norm_birds))",
    "cows_arent_birds":              "Forall(var_cows, Not(Bird(var_cows)))",
    "penguins_are_pengiuns":         "Forall(var_penguins, Penguin(var_penguins))",
    "non_penguins_arent_penguins":   "Forall(var_nonpenguins, Not(Penguin(var_nonpenguins)))",
    "ostriches_are_ostriches":       "Forall(var_ostriches, Ostrich(var_ostriches))",
    "non_ostriches_arent_ostriches": "Forall(var_nonostriches, Not(Ostrich(var_nonostriches)))",
    "penguins_are_birds":            "Forall(var_animals, Implies(Penguin(var_animals), Bird(var_animals)))",
    "ostriches_are_birds":           "Forall(var_animals, Implies(Ostrich(var_animals), Bird(var_animals)))",
    "all_birds_fly":                 "Forall(var_animals, Implies(Bird(var_animals), Fly(var_animals)))",
    "non_birds_cant_fly":            "Forall(var_animals, Implies(Not(Bird(var_animals)), Not(Fly(var_animals))))",
    "penguins_cant_fly":             "Forall(var_animals, Implies(Penguin(var_animals), Not(Fly(var_animals))))",
    "ostriches_cant_fly":            "Forall(var_animals, Implies(Ostrich(var_animals), Not(Fly(var_animals))))",
}

TEST_RULES = {
    "norm_birds_fly":        "Forall(var_norm_birds, Fly(var_norm_birds))",
    "penguins_are_birds":    "Forall(var_penguins, Bird(var_penguins))",
    "penguins_fly":          "Forall(var_penguins, Fly(var_penguins))",
    "ostriches_fly":         "Forall(var_ostriches, Fly(var_ostriches))",
    "cows_fly":              "Forall(var_cows, Fly(var_cows))",
    "penguins_are_penguins": "Forall(var_penguins, Penguin(var_penguins))",
}

S1_KEYS = [
    "norm_birds_are_birds", "cows_arent_birds",
    "penguins_are_pengiuns", "non_penguins_arent_penguins",
    "ostriches_are_ostriches", "non_ostriches_arent_ostriches",
]
S2_NEW_KEYS = ["penguins_are_birds", "ostriches_are_birds", "all_birds_fly", "non_birds_cant_fly"]
S3_NEW_KEYS = ["penguins_cant_fly", "ostriches_cant_fly"]
ALL_PRIOR_S3 = S1_KEYS + S2_NEW_KEYS   # pool for stage-3 rehearsal (10 rules, sample 2)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def set_all_seeds(seed):
    random.seed(seed)        # fixes random.sample rehearsal draws (missing in originals)
    np.random.seed(seed)     # matches original np.random.seed call (has no effect on torch.rand)
    torch.manual_seed(seed)  # seeds entity embeddings AND MLP weights from a single position
    # NOTE: the notebook called np.random.seed THEN initialised entities with torch.rand
    # (np seed has no effect on torch), then called torch.manual_seed FRESH before MLPs,
    # so MLP weights started at position 0. Here torch is seeded once before everything,
    # so entities consume positions 0..N and MLPs start at position N+1. This differs from
    # the notebook's MLP initialisation but makes the full run reproducible. Matches
    # sf_sweep.py convention.


# ---------------------------------------------------------------------------
# MLP — verbatim from notebook
# ---------------------------------------------------------------------------

class MLP(torch.nn.Module):
    def __init__(self, layer_sizes=(16, 16, 8, 1)):
        super().__init__()
        self.elu = torch.nn.ELU()
        self.sigmoid = torch.nn.Sigmoid()
        self.linear_layers = torch.nn.ModuleList([
            torch.nn.Linear(layer_sizes[i - 1], layer_sizes[i])
            for i in range(1, len(layer_sizes))
        ])

    def forward(self, *x):
        x = list(x)
        x = x[0] if len(x) == 1 else torch.cat(x, dim=1)
        for layer in self.linear_layers[:-1]:
            x = self.elu(layer(x))
        return self.sigmoid(self.linear_layers[-1](x))


# ---------------------------------------------------------------------------
# Variable namespace — called fresh each training step to pick up updated embeddings
# ---------------------------------------------------------------------------

def _make_ns(birds, penguins, cows, ostriches,
             Bird, Fly, Penguin, Ostrich,
             And, Not, Implies, Forall, Exists):
    var_animals = ltn.Variable("animals", torch.stack(
        [v.value for v in birds.values()] +
        [v.value for v in cows.values()] +
        [v.value for v in penguins.values()] +
        [v.value for v in ostriches.values()]
    ))
    var_norm_birds   = ltn.Variable("birds",    torch.stack([v.value for v in birds.values()]))
    var_cows         = ltn.Variable("cows",     torch.stack([v.value for v in cows.values()]))
    var_penguins     = ltn.Variable("penguins", torch.stack([v.value for v in penguins.values()]))
    var_nonpenguins  = ltn.Variable("not_penguins", torch.stack(
        [v.value for v in birds.values()] +
        [v.value for v in cows.values()] +
        [v.value for v in ostriches.values()]
    ))
    var_ostriches    = ltn.Variable("ostriches",     torch.stack([v.value for v in ostriches.values()]))
    var_nonostriches = ltn.Variable("not_ostriches", torch.stack(
        [v.value for v in birds.values()] +
        [v.value for v in cows.values()] +
        [v.value for v in penguins.values()]
    ))
    return dict(
        Bird=Bird, Fly=Fly, Penguin=Penguin, Ostrich=Ostrich,
        And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
        var_animals=var_animals, var_norm_birds=var_norm_birds,
        var_cows=var_cows, var_penguins=var_penguins,
        var_nonpenguins=var_nonpenguins,
        var_ostriches=var_ostriches, var_nonostriches=var_nonostriches,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _train_stage(epochs, new_keys, pool_keys, sample_n,
                 birds, penguins, cows, ostriches,
                 Bird, Fly, Penguin, Ostrich,
                 And, Not, Implies, Forall, Exists):
    """Run one curriculum stage. Returns final sat value.

    Optimizer is re-created each stage (matches notebook — discards momentum).
    Adaptive-p: SatAgg starts at p=2, promotes to p=5 once sat >= 0.9.
    """
    optimizer = Adam(
        list(Bird.parameters()) + list(Fly.parameters()) +
        list(Penguin.parameters()) + list(Ostrich.parameters()) +
        [v.value for v in birds.values()] +
        [v.value for v in penguins.values()] +
        [v.value for v in ostriches.values()] +
        [v.value for v in cows.values()],
        lr=LEARNING_RATE,
    )
    SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2))
    sat_val = 0.0

    for _ in range(epochs):
        optimizer.zero_grad()
        ns = _make_ns(birds, penguins, cows, ostriches,
                      Bird, Fly, Penguin, Ostrich,
                      And, Not, Implies, Forall, Exists)
        if pool_keys:
            pool   = [eval(RULES[k], ns) for k in pool_keys]
            axioms = random.sample(pool, sample_n) + [eval(RULES[k], ns) for k in new_keys]
        else:
            axioms = [eval(RULES[k], ns) for k in new_keys]

        sat = SatAgg(*axioms)
        (1.0 - sat).backward()
        optimizer.step()
        sat_val = sat.item()
        if sat_val >= 0.9:
            SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))

    return sat_val


# ---------------------------------------------------------------------------
# Full KC run
# ---------------------------------------------------------------------------

def run_kc(seed):
    set_all_seeds(seed)

    And     = ltn.Connective(ltn.fuzzy_ops.AndProd())
    Not     = ltn.Connective(ltn.fuzzy_ops.NotStandard())
    Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
    Exists  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=5), quantifier="e")
    Forall  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=5), quantifier="f")

    birds     = {n: ltn.Constant(torch.rand((EMBEDDING_SIZE,)), trainable=True) for n in range(NUM_BIRDS)}
    penguins  = {n: ltn.Constant(torch.rand((EMBEDDING_SIZE,)), trainable=True) for n in range(NUM_PENGUINS)}
    cows      = {n: ltn.Constant(torch.rand((EMBEDDING_SIZE,)), trainable=True) for n in range(NUM_COWS)}
    ostriches = {n: ltn.Constant(torch.rand((EMBEDDING_SIZE,)), trainable=True) for n in range(NUM_OSTRICHES)}

    Bird    = ltn.Predicate(MLP(LAYER_SIZES))
    Fly     = ltn.Predicate(MLP(LAYER_SIZES))
    Penguin = ltn.Predicate(MLP(LAYER_SIZES))
    Ostrich = ltn.Predicate(MLP(LAYER_SIZES))

    shared = dict(birds=birds, penguins=penguins, cows=cows, ostriches=ostriches,
                  Bird=Bird, Fly=Fly, Penguin=Penguin, Ostrich=Ostrich,
                  And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists)

    # Stage 1: propositional classification facts (500 epochs, adaptive-p)
    s1_sat = _train_stage(EPOCHS_S1, S1_KEYS, None, 0, **shared)

    # Stage 2: inheritance + flight rules + 4-of-6 S1 rehearsal (1000 epochs, adaptive-p)
    s2_sat = _train_stage(EPOCHS_S23, S2_NEW_KEYS, S1_KEYS, 4, **shared)

    # Stage 3: exception rules + 2-of-10 prior rehearsal (1000 epochs, adaptive-p)
    s3_sat = _train_stage(EPOCHS_S23, S3_NEW_KEYS, ALL_PRIOR_S3, 2, **shared)

    with torch.no_grad():
        ns = _make_ns(**shared)
        metrics = {k: eval(TEST_RULES[k], ns).value.item() for k in TEST_RULES}

    metrics["stage1_final_sat"] = s1_sat
    metrics["stage2_final_sat"] = s2_sat
    metrics["stage3_final_sat"] = s3_sat
    metrics["kc_failure"]       = int(metrics["penguins_fly"] > 0.5)
    return metrics


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "seed", "penguins_fly", "norm_birds_fly", "penguins_are_birds",
    "ostriches_fly", "cows_fly", "penguins_are_penguins",
    "kc_failure", "stage1_final_sat", "stage2_final_sat", "stage3_final_sat",
]


def _wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom  = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def print_summary(runs):
    n        = len(runs)
    failures = sum(r["kc_failure"] for r in runs)
    lo, hi   = _wilson_ci(failures, n)

    print(f"\n  === KC Seed Expansion (N={n}) ===")
    print(f"  Failures: {failures}/{n} = {failures/n:.1%}  "
          f"Wilson 95% CI: [{lo:.1%}, {hi:.1%}]")

    metrics = ["penguins_fly", "norm_birds_fly", "penguins_are_birds",
               "ostriches_fly", "cows_fly", "penguins_are_penguins"]
    for m in metrics:
        vals = [r[m] for r in runs]
        mn = statistics.mean(vals)
        sd = statistics.stdev(vals) if n > 1 else 0.0
        print(f"  {m:<30} mean={mn:.4f}  sd={sd:.4f}")

    for stage in ["stage1_final_sat", "stage2_final_sat", "stage3_final_sat"]:
        mn = statistics.mean(r[stage] for r in runs)
        print(f"  {stage:<30} mean={mn:.4f}")

    failed_seeds = [r["seed"] for r in runs if r["kc_failure"]]
    reproduced   = KNOWN_FAILURE_SEED in failed_seeds
    print(f"\n  Known failure seed {KNOWN_FAILURE_SEED} reproduced: {'YES' if reproduced else 'NO'}")
    if failed_seeds:
        print(f"  Failed seeds: {failed_seeds}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="PET KC seed expansion (E-PET-1)")
    parser.add_argument("--seeds",     type=int,          default=21,
                        help="Number of seeds to run (taken from DEFAULT_SEEDS list)")
    parser.add_argument("--seed-list", type=int, nargs="+",
                        help="Explicit seed list (overrides --seeds)")
    parser.add_argument("--no-wandb",  action="store_true")
    parser.add_argument("--output",    default="pet_kc_sweep_results.csv")
    args = parser.parse_args()

    seeds = args.seed_list if args.seed_list else DEFAULT_SEEDS[: args.seeds]
    print(f"Running: KC condition, N={len(seeds)} seeds")

    all_results = []
    for seed in seeds:
        print(f"  seed={seed} ...", end=" ", flush=True)
        res = run_kc(seed)
        res["seed"] = seed
        all_results.append(res)

        if not args.no_wandb:
            try:
                import wandb
                run = wandb.init(
                    project="PET_Sweep_KC",
                    group="KC",
                    name=f"KC_seed{seed}",
                    config={"condition": "KC", "seed": seed,
                            "embedding_size": EMBEDDING_SIZE,
                            "epochs_s1": EPOCHS_S1, "epochs_s23": EPOCHS_S23,
                            "learning_rate": LEARNING_RATE},
                    reinit=True,
                )
                wandb.log({k: v for k, v in res.items() if k != "seed"})
                run.finish()
            except Exception as e:
                print(f"[W&B: {e}]", end=" ")

        print(f"penguins_fly={res['penguins_fly']:.4f}  failure={res['kc_failure']}")

    print_summary(all_results)

    out = Path(args.output)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
