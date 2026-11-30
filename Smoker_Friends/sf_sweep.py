# -*- coding: utf-8 -*-
"""
Smoker & Friends reproducibility sweep.

Axiom definitions, stage logic, and hyperparameters are copied verbatim from
the original notebooks. The only differences are:
  1. random.seed(seed) added so random.sample rehearsal draws are deterministic.
  2. wandb is optional (--no-wandb flag).
  3. All conditions run in one script.

Usage (from Smoker_Friends/):
    python sf_sweep.py --seeds 20 --no-wandb   # the thesis configuration
    python sf_sweep.py --seeds 20
"""

import argparse
import csv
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

ltn.device = torch.device("cpu")   # original notebooks did not use CUDA


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def set_all_seeds(seed):
    random.seed(seed)       # fixes random.sample (missing in originals)
    np.random.seed(seed)    # matches originals
    torch.manual_seed(seed) # matches originals


# ---------------------------------------------------------------------------
# MLP — verbatim from all three notebooks
# ---------------------------------------------------------------------------

class MLP(torch.nn.Module):
    def __init__(self, layer_sizes=(10, 16, 16, 1)):
        super(MLP, self).__init__()
        self.elu = torch.nn.ELU()
        self.sigmoid = torch.nn.Sigmoid()
        self.linear_layers = torch.nn.ModuleList(
            [torch.nn.Linear(layer_sizes[i - 1], layer_sizes[i])
             for i in range(1, len(layer_sizes))]
        )

    def forward(self, *x):
        x = list(x)
        if len(x) == 1:
            x = x[0]
        else:
            x = torch.cat(x, dim=1)
        for layer in self.linear_layers[:-1]:
            x = self.elu(layer(x))
        return self.sigmoid(self.linear_layers[-1](x))


# ---------------------------------------------------------------------------
# Dataset constants
# ---------------------------------------------------------------------------

friends = [
    ("a","b"),("a","e"),("a","f"),("a","g"),
    ("b","c"),("c","d"),("e","f"),("g","h"),
    ("i","j"),("j","m"),("k","l"),("m","n"),
]
not_friends = [
    ("a","c"),("a","d"),("a","h"),("a","i"),("a","j"),("a","k"),("a","l"),("a","m"),("a","n"),
    ("b","d"),("b","e"),("b","f"),("b","g"),("b","h"),("b","i"),("b","j"),("b","k"),("b","l"),("b","m"),("b","n"),
    ("c","e"),("c","f"),("c","g"),("c","h"),("c","i"),("c","j"),("c","k"),("c","l"),("c","m"),("c","n"),
    ("d","e"),("d","f"),("d","g"),("d","h"),("d","i"),("d","j"),("d","k"),("d","l"),("d","m"),("d","n"),
    ("e","g"),("e","h"),("e","i"),("e","j"),("e","k"),("e","l"),("e","m"),("e","n"),
    ("f","g"),("f","h"),("f","i"),("f","j"),("f","k"),("f","l"),("f","m"),("f","n"),
    ("g","i"),("g","j"),("g","k"),("g","l"),("g","m"),("g","n"),
    ("h","i"),("h","j"),("h","k"),("h","l"),("h","m"),("h","n"),
    ("i","k"),("i","l"),("i","m"),("i","n"),
    ("j","k"),("j","l"),("j","n"),
    ("k","m"),("k","n"),
    ("l","m"),("l","n"),
]
smokers   = ["a","e","f","g","j","n"]
cancerous = ["a","e"]
g1 = "abcdefgh"
g2 = "ijklmn"
embedding_size   = 16
layer_sizes      = (16, 16, 8, 1)
learning_rate    = 0.001
epochs_per_stage = 1000


# ---------------------------------------------------------------------------
# Rules dict — verbatim from TS/KC notebooks (canonical version).
# Note: the Baseline notebook had a bug in non_friends_arent_friends (referenced
# undefined `ppl` instead of `g`). We use the TS/KC definition for all conditions
# since it is well-formed.
# ---------------------------------------------------------------------------

RULES = {
    "known_friends_are_friends":
        "SatAgg(*[Friends(ppl[x], ppl[y]) for (x, y) in friends])",
    "non_friends_arent_friends":
        "SatAgg(*[Not(Friends(ppl[x], ppl[y])) for (x, y) in not_friends])",
    "known_smokers_smoke":
        "SatAgg(*[Smokes(ppl[x]) for x in smokers])",
    "nonsmokers_dont_smoke":
        "SatAgg(*[Not(Smokes(ppl[x])) for x in ppl if x not in smokers])",
    "known_cancerous_have_cancer":
        "SatAgg(*[Cancer(ppl[x]) for x in cancerous])",
    "noncancerous_dont_have_cancer":
        "SatAgg(*[Not(Cancer(ppl[x])) for x in g1 if x not in cancerous])",
    "friendship_is_antireflexive":
        "Forall(var_p, Not(Friends(var_p, var_p)))",
    "friendship_is_symmetric":
        "Forall([var_p, var_q], Implies(Friends(var_p, var_q), Friends(var_q, var_p)))",
    "everyone_has_a_friend":
        "Forall(var_p, Exists(var_q, Friends(var_p, var_q)))",
    "smokers_friends_smoke":
        "Forall([var_p, var_q], Implies(And(Friends(var_p, var_q), Smokes(var_p)), Smokes(var_q)))",
    "smokers_have_cancer":
        "Forall(var_p, Implies(Smokes(var_p), Cancer(var_p)))",
    "nonsmokers_dont_have_cancer":
        "Forall(var_p, Implies(Not(Smokes(var_p)), Not(Cancer(var_p))))",
}

EVAL_KEYS = list(RULES.keys())
KB_SAT_KEYS = [
    "known_friends_are_friends", "known_smokers_smoke", "known_cancerous_have_cancer",
    "friendship_is_antireflexive", "smokers_friends_smoke",
    "smokers_have_cancer", "nonsmokers_dont_have_cancer",
]

# ---------------------------------------------------------------------------
# Reporting-only combined "data" rows (Task 3 mapping). NOT used in training and
# NOT part of kb_sat — these only exist so the thesis F(x,y)/S(x)/C(x) rows can
# be reproduced exactly. Each is a SINGLE SatAgg over the full grounding of the
# predicate (positive facts AND negated negative facts), which is the natural
# "how well is this predicate learned" measure and what the notebooks' heatmap
# rows reflect. Combining the two scalar rule sats post-hoc would NOT be
# equivalent under pME(p=2) aggregation, hence we evaluate the joint SatAgg here.
# ---------------------------------------------------------------------------

DATA_ROW_RULES = {
    "data_F":
        "SatAgg(*[Friends(ppl[x], ppl[y]) for (x, y) in friends], "
        "*[Not(Friends(ppl[x], ppl[y])) for (x, y) in not_friends])",
    "data_S":
        "SatAgg(*[Smokes(ppl[x]) for x in smokers], "
        "*[Not(Smokes(ppl[x])) for x in ppl if x not in smokers])",
    "data_C":
        "SatAgg(*[Cancer(ppl[x]) for x in cancerous], "
        "*[Not(Cancer(ppl[x])) for x in g1 if x not in cancerous])",
}


def _eval_rules(keys, local_ns):
    """Eval rule expressions with all needed names in local_ns."""
    return [eval(RULES[k], local_ns) for k in keys]


def _make_ns(ppl, Smokes, Friends, Cancer, SatAgg, And, Not, Implies, Forall, Exists):
    """Build the namespace that rule eval strings expect."""
    var_p = ltn.Variable("p", torch.stack([ppl[p].value for p in ppl]))
    var_q = ltn.Variable("q", torch.stack([ppl[p].value for p in ppl]))
    return dict(ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
                SatAgg=SatAgg, And=And, Not=Not, Implies=Implies,
                Forall=Forall, Exists=Exists,
                var_p=var_p, var_q=var_q,
                friends=friends, not_friends=not_friends,
                smokers=smokers, cancerous=cancerous, g1=g1, g2=g2)


def _val(x):
    """Extract scalar from tensor or LTNObject (Forall/Exists return LTNObject)."""
    v = x.value if hasattr(x, "value") else x
    return v.detach().item()


def _evaluate(ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists):
    """Compute all axiom satisfactions at end of training."""
    SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2))
    ns = _make_ns(ppl, Smokes, Friends, Cancer, SatAgg,
                  And, Not, Implies, Forall, Exists)
    result = {}
    for k in EVAL_KEYS:
        result[k] = _val(eval(RULES[k], ns))
    kb_tensors = [eval(RULES[k], ns) for k in KB_SAT_KEYS]
    result["kb_sat"] = _val(SatAgg(*kb_tensors))
    # Reporting-only combined data rows (not part of kb_sat).
    for k, expr in DATA_ROW_RULES.items():
        result[k] = _val(eval(expr, ns))
    return result


def _train(stage_keys, pool_keys, sample_n, new_keys,
           ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists,
           use_adaptive_p):
    """Run one training stage. stage_keys = all axioms for this stage (if no sampling).
    If pool_keys is set, sample sample_n from pool and append new_keys."""
    optimizer = Adam(
        list(Smokes.parameters()) + list(Friends.parameters()) +
        list(Cancer.parameters()) + [v.value for v in ppl.values()],
        lr=learning_rate
    )
    SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2))

    for _ in range(epochs_per_stage):
        optimizer.zero_grad()
        ns = _make_ns(ppl, Smokes, Friends, Cancer, SatAgg,
                      And, Not, Implies, Forall, Exists)
        if pool_keys:
            pool = [eval(RULES[k], ns) for k in pool_keys]
            replay = random.sample(pool, sample_n)
            axioms = replay + [eval(RULES[k], ns) for k in new_keys]
        else:
            axioms = [eval(RULES[k], ns) for k in stage_keys]
        sat = SatAgg(*axioms)
        (1.0 - sat).backward()
        optimizer.step()
        if use_adaptive_p and sat.item() >= 0.9:
            SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def _init(seed):
    set_all_seeds(seed)
    And     = ltn.Connective(ltn.fuzzy_ops.AndProd())
    Not     = ltn.Connective(ltn.fuzzy_ops.NotStandard())
    Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
    Exists  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=5), quantifier="e")
    Forall  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=5), quantifier="f")
    ppl = {l: ltn.Constant(torch.rand((embedding_size,)), trainable=True)
           for l in g1 + g2}
    Smokes  = ltn.Predicate(MLP(layer_sizes=layer_sizes))
    Friends = ltn.Predicate(MLP(layer_sizes=(32, 16, 8, 1)))
    Cancer  = ltn.Predicate(MLP(layer_sizes=layer_sizes))
    return ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists


def _eval_stage(stage, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists):
    """Evaluate all axioms at the end of a stage and tag the row with `stage`."""
    with torch.no_grad():
        res = _evaluate(ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists)
    res["stage"] = stage
    return res


def run_baseline(seed):
    ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists = _init(seed)
    _train(
        stage_keys=list(RULES.keys()),
        pool_keys=None, sample_n=0, new_keys=None,
        ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
        And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
        use_adaptive_p=True,
    )
    return [_eval_stage(1, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists)]


def run_ts(seed):
    ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists = _init(seed)
    stages = []

    # Stage 1: friendship axioms
    _train(stage_keys=[
               "known_friends_are_friends", "non_friends_arent_friends",
               "friendship_is_antireflexive", "friendship_is_symmetric",
               "everyone_has_a_friend",
           ],
           pool_keys=None, sample_n=0, new_keys=None,
           ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
           And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
           use_adaptive_p=False)
    stages.append(_eval_stage(1, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists))

    # Stage 2: smoker axioms + 3-of-5 friendship rehearsal
    _train(stage_keys=None,
           pool_keys=[
               "known_friends_are_friends", "non_friends_arent_friends",
               "friendship_is_antireflexive", "friendship_is_symmetric",
               "everyone_has_a_friend",
           ],
           sample_n=3,
           new_keys=["known_smokers_smoke", "nonsmokers_dont_smoke", "smokers_friends_smoke"],
           ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
           And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
           use_adaptive_p=False)
    stages.append(_eval_stage(2, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists))

    # Stage 3: cancer axioms + 4-of-8 prior rehearsal
    _train(stage_keys=None,
           pool_keys=[
               "known_friends_are_friends", "non_friends_arent_friends",
               "friendship_is_antireflexive", "friendship_is_symmetric",
               "everyone_has_a_friend",
               "known_smokers_smoke", "nonsmokers_dont_smoke", "smokers_friends_smoke",
           ],
           sample_n=4,
           new_keys=[
               "known_cancerous_have_cancer", "noncancerous_dont_have_cancer",
               "smokers_have_cancer", "nonsmokers_dont_have_cancer",
           ],
           ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
           And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
           use_adaptive_p=False)
    stages.append(_eval_stage(3, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists))

    return stages


def run_kc(seed):
    ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists = _init(seed)

    stages = []

    # Stage 1: propositional facts (adaptive-p active)
    _train(stage_keys=[
               "known_friends_are_friends", "non_friends_arent_friends",
               "known_smokers_smoke", "nonsmokers_dont_smoke",
               "known_cancerous_have_cancer", "noncancerous_dont_have_cancer",
           ],
           pool_keys=None, sample_n=0, new_keys=None,
           ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
           And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
           use_adaptive_p=True)
    stages.append(_eval_stage(1, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists))

    # Stage 2: friendship/smoker rules + 4-of-6 propositional rehearsal
    _train(stage_keys=None,
           pool_keys=[
               "known_friends_are_friends", "non_friends_arent_friends",
               "known_smokers_smoke", "nonsmokers_dont_smoke",
               "known_cancerous_have_cancer", "noncancerous_dont_have_cancer",
           ],
           sample_n=4,
           new_keys=[
               "friendship_is_antireflexive", "friendship_is_symmetric",
               "everyone_has_a_friend", "smokers_friends_smoke",
           ],
           ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
           And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
           use_adaptive_p=True)
    stages.append(_eval_stage(2, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists))

    # Stage 3: cancer rules + 2-of-10 prior rehearsal
    _train(stage_keys=None,
           pool_keys=[
               "known_friends_are_friends", "non_friends_arent_friends",
               "known_smokers_smoke", "nonsmokers_dont_smoke",
               "known_cancerous_have_cancer", "noncancerous_dont_have_cancer",
               "friendship_is_antireflexive", "friendship_is_symmetric",
               "everyone_has_a_friend", "smokers_friends_smoke",
           ],
           sample_n=2,
           new_keys=["smokers_have_cancer", "nonsmokers_dont_have_cancer"],
           ppl=ppl, Smokes=Smokes, Friends=Friends, Cancer=Cancer,
           And=And, Not=Not, Implies=Implies, Forall=Forall, Exists=Exists,
           use_adaptive_p=True)
    stages.append(_eval_stage(3, ppl, Smokes, Friends, Cancer, And, Not, Implies, Forall, Exists))

    return stages


# ---------------------------------------------------------------------------
# Reporting & main
# ---------------------------------------------------------------------------

REPORT_KEYS = [
    "data_F", "data_S", "data_C",
    "friendship_is_antireflexive", "smokers_friends_smoke",
    "smokers_have_cancer", "nonsmokers_dont_have_cancer", "kb_sat",
]
LABELS = ["F(x,y)", "S(x)", "C(x)", "~F(x,x)", "F^S->S", "S->C", "~S->~C", "KB SAT"]
THESIS = {
    "Baseline": [0.865, 0.825, 0.919, 0.998, 0.716, 0.715, 0.917, 0.813],
    "TS":       [0.821, 0.731, 0.969, 0.996, 0.615, 0.806, 0.910, 0.780],
    "KC":       [0.876, 0.653, 0.999, 0.995, 0.497, 0.978, 0.991, 0.732],
}
DEFAULT_SEEDS = [42, 123, 456, 789, 1337, 2024, 31415, 99, 7777, 12345,
                 111, 222, 333, 444, 555, 666, 777, 888, 999, 1000]
CONDITION_FNS = {"Baseline": run_baseline, "TS": run_ts, "KC": run_kc}


def print_summary(cond, runs):
    """runs = list of final-stage result dicts (one per seed)."""
    th = THESIS[cond]
    print(f"\n  === {cond} (n={len(runs)}) ===")
    print(f"  {'':25} {'Mean':>7} {'SD':>7} {'Min':>7} {'Max':>7} {'Thesis':>7} {'In range':>10}")
    print("  " + "-" * 72)
    for k, lab, t in zip(REPORT_KEYS, LABELS, th):
        vals = [r[k] for r in runs]
        mn = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        lo, hi = min(vals), max(vals)
        tag = "YES" if lo <= t <= hi else ("ABOVE MAX" if t > hi else "BELOW MIN")
        print(f"  {lab:25} {mn:>7.4f} {sd:>7.4f} {lo:>7.4f} {hi:>7.4f} {t:>7.3f} {tag:>10}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-list", type=int, nargs="+")
    parser.add_argument("--condition", choices=["Baseline","TS","KC","all"], default="all")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--output", default="sf_sweep_results_full.csv")
    args = parser.parse_args()

    seeds = args.seed_list if args.seed_list else DEFAULT_SEEDS[:args.seeds]
    conditions = list(CONDITION_FNS.keys()) if args.condition == "all" else [args.condition]
    print(f"Running: conditions={conditions}, n_seeds={len(seeds)}\n")

    all_results = []          # one row per condition x stage x seed
    for condition in conditions:
        fn = CONDITION_FNS[condition]
        cond_final_runs = []  # final-stage row per seed (for the console summary)
        for seed in seeds:
            print(f"  {condition} seed={seed} ...", end=" ", flush=True)
            stage_rows = fn(seed)          # list of per-stage dicts
            for res in stage_rows:
                res["condition"] = condition
                res["seed"] = seed
                all_results.append(res)
            final = stage_rows[-1]
            cond_final_runs.append(final)
            if not args.no_wandb:
                try:
                    import wandb
                    run = wandb.init(project="Smoker_Friends_Sweep", group=condition,
                                     name=f"{condition}_seed{seed}",
                                     config={"condition": condition, "seed": seed,
                                             "embedding_size": embedding_size,
                                             "epochs_per_stage": epochs_per_stage,
                                             "learning_rate": learning_rate},
                                     reinit=True)
                    for res in stage_rows:
                        wandb.log({k: v for k, v in res.items()
                                   if k not in ("condition", "seed")})
                    run.finish()
                except Exception as e:
                    print(f"[W&B: {e}]", end=" ")
            print(f"kb_sat={final['kb_sat']:.4f}  S->C={final['smokers_have_cancer']:.4f}")
        print_summary(condition, cond_final_runs)
        print()

    out = Path(args.output)
    all_keys = ["condition", "stage", "seed"] + REPORT_KEYS + [
        k for k in EVAL_KEYS if k not in REPORT_KEYS
    ]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
