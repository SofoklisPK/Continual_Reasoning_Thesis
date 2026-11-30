"""Hyperparameter / curriculum sweep for bAbI Task 1 (thesis Chapter 5, Task 1 results tables).

The thesis tables pool 353 unary-predicate and 216 binary-predicate runs that were accumulated
over several sweeps of this kind and logged to Weights & Biases (projects
"bAbI_unaryPredicates_grid" and "bAbI_binaryPredicates"). Every axis below takes a list, so any
slice of that configuration space can be re-run; the defaults are the last sweep recorded for
each formulation.

Values explored in the thesis (Chapter 5 tables):
  embedding      one_hot (size 4) | random of size 2, 4, 8, 16
  learning rate  0.001 0.005 0.01 0.02 0.05 0.1 0.2 0.3 0.5
  weight decay   0 0.0002 0.0005 0.001 0.002 0.005 0.01
  epochs/stage   10 20 50 100
  mode           baseline naive two_per_stage one_per_stage
  recall mode    uniform linear exponential

Usage (from bAbI_dataset/Task1/):
    python run_task1_grid.py --formulation unary
    python run_task1_grid.py --formulation binary --lr 0.05 --epochs 50 100 --modes naive one_per_stage
"""
import argparse
import itertools

from bAbI_CR_trainer_binaryPredicates import bAbI_Trainer_binaryPredicates
from bAbI_CR_trainer_unaryPredicates import bAbI_Trainer_unaryPredicates

DEFAULTS = {
    "unary": dict(emb_sizes=[4, 16], lr=[0.05, 0.1], wd=[0.0005, 0.001],
                  modes=["one_per_stage", "two_per_stage"]),
    "binary": dict(emb_sizes=[4, 16], lr=[0.05, 0.1, 0.5], wd=[0.001, 0.0005],
                   modes=["naive", "one_per_stage", "two_per_stage"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formulation", choices=["unary", "binary"], required=True)
    ap.add_argument("--seed", type=int, default=1690816469)
    ap.add_argument("--embedding-type", choices=["random", "one_hot"], default="random")
    ap.add_argument("--emb-sizes", type=int, nargs="+")
    ap.add_argument("--lr", type=float, nargs="+")
    ap.add_argument("--wd", type=float, nargs="+")
    ap.add_argument("--epochs", type=int, nargs="+", default=[100])
    ap.add_argument("--modes", nargs="+",
                    choices=["baseline", "naive", "two_per_stage", "one_per_stage"])
    ap.add_argument("--recall-modes", nargs="+", default=["uniform", "linear", "exponential"],
                    choices=["uniform", "linear", "exponential"])
    ap.add_argument("--no-early-stopping", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    d = DEFAULTS[args.formulation]
    emb_sizes = args.emb_sizes or d["emb_sizes"]
    lrs = args.lr or d["lr"]
    wds = args.wd or d["wd"]
    modes = args.modes or d["modes"]
    unary = args.formulation == "unary"
    trainer_cls = bAbI_Trainer_unaryPredicates if unary else bAbI_Trainer_binaryPredicates

    for ep, lr, emb, recall, mode, wd in itertools.product(
            args.epochs, lrs, emb_sizes, args.recall_modes, modes, wds):
        config = {
            "embedding_size": emb,
            "embedding_type": args.embedding_type,
            "seed": args.seed,
            "layer_sizes": (emb, 1) if unary else (2 * emb, 1),
            "learning_rate": lr,
            "weight_decay": wd,
            "epochs_per_stage": ep,
            "datapath": f"Data/task_qa1_train_parsed_{args.formulation}Predicates.txt",
            "mode": mode,
            "wandb_logging": not args.no_wandb,
            "wandb_project_name": "bAbI_unaryPredicates_grid",
            "recall_mode": recall,
            "early_stopping": not args.no_early_stopping,
        }
        print("config:", config)
        model = trainer_cls(config)
        print("final_accuracy:", model.train_and_test())


if __name__ == "__main__":
    main()
