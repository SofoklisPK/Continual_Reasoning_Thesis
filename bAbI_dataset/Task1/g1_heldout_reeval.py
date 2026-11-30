# -*- coding: utf-8 -*-
"""
G1 held-out re-evaluation for bAbI Task 1 (paper gate G1; see
PhD-Dissertation---Working-draft/papers/paper4_outline.md).

Protocol finding this script answers: all 353 unary + 216 binary runs trained
AND evaluated on Data/task_qa1_train_parsed_unaryPredicates.txt (200 stories),
which is also the set the hyperparameter grid was selected on; the parsed test
split was never used by any runner. There is no within-run epoch/checkpoint
selection (code-level: the wandb summary 'accuracy' is the final cumulative
fraction; verified empirically against the archived W&B runs), so the sole
exposure is grid-level selection. This script evaluates the train-split-selected
best configuration (and its naive/baseline ablations at identical
hyperparameters) on the untouched test split, across seeds, and re-runs the
same configs on the train split for a matched comparison.

Run from bAbI_dataset/Task1:
    python g1_heldout_reeval.py [--modes m1,m2] [--seeds s1,s2] [--splits test,train]
Results appended incrementally to g1_heldout_reeval_results.json.
"""

import argparse
import json
import time
from pathlib import Path

from bAbI_CR_trainer_unaryPredicates import bAbI_Trainer_unaryPredicates

RESULTS = Path(__file__).resolve().parent / "g1_heldout_reeval_results.json"  # overridden by --out

# The train-split-selected best configuration (bAbI_qa1_unaryPredicates_bestmodel.ipynb)
BASE_CONFIG = {
    "embedding_size": 4,
    "embedding_type": "random",
    "layer_sizes": (4, 1),
    "learning_rate": 0.1,
    "epochs_per_stage": 100,
    "weight_decay": 0.0005,
    "recall_mode": "exponential",
    "wandb_logging": False,
    "early_stopping": True,
    "wandb_project_name": "none",
}

SPLITS = {
    "test": "Data/task_qa1_test_parsed_unaryPredicates.txt",
    "train": "Data/task_qa1_train_parsed_unaryPredicates.txt",
}


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return []


def save_results(results):
    RESULTS.write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="one_per_stage,naive,baseline")
    parser.add_argument("--seeds", default="1715717511,1,2,3,4")
    parser.add_argument("--splits", default="test,train")
    parser.add_argument("--out", default=None,
                        help="results filename (for parallel workers); default g1_heldout_reeval_results.json")
    args = parser.parse_args()

    global RESULTS
    if args.out:
        RESULTS = Path(__file__).resolve().parent / args.out

    modes = args.modes.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    splits = args.splits.split(",")

    results = load_results()
    done = {(r["mode"], r["seed"], r["split"]) for r in results}

    for split in splits:
        for mode in modes:
            for seed in seeds:
                key = (mode, seed, split)
                if key in done:
                    print(f"skip (done): {key}")
                    continue
                config = dict(BASE_CONFIG)
                config.update(seed=seed, mode=mode, datapath=SPLITS[split])
                t0 = time.time()
                trainer = bAbI_Trainer_unaryPredicates(config)
                acc = trainer.train_and_test()
                elapsed = time.time() - t0
                rec = {"mode": mode, "seed": seed, "split": split,
                       "accuracy": acc, "seconds": round(elapsed, 1),
                       "config": {k: v for k, v in config.items()
                                  if k not in ("wandb_logging", "wandb_project_name")}}
                results.append(rec)
                save_results(results)
                print(f"DONE {key}: accuracy={acc:.4f} ({elapsed:.0f}s)")

    # summary
    from collections import defaultdict
    import statistics
    groups = defaultdict(list)
    for r in results:
        groups[(r["split"], r["mode"])].append(r["accuracy"])
    print("\n=== summary (mean +/- sd) ===")
    for (split, mode), vals in sorted(groups.items()):
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{split:>5} {mode:<15} n={len(vals)} {statistics.mean(vals):.4f} +/- {sd:.4f}")


if __name__ == "__main__":
    main()
