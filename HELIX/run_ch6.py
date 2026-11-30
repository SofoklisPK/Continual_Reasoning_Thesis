"""Launch the HELIX runs behind the thesis Chapter 6 results.

Every experiment shares the base configuration below (shared full-grid encoder, recurrent
puzzle head, Lukasiewicz cell OR, confidence-gated coupling). Run from the repository root,
after downloading the data with HELIX/data/download.py. Each run's console output goes to
runs/<name>.log.

Experiments (thesis Chapter 6, section "The HELIX Implementation and Empirical Evaluation"):
  joint       joint training loop with coupling ramp, official 4x4 splits
              (thesis: seed 0 on splits 01-10, seeds 1-2 on splits 01-07)
  curriculum  six-stage curriculum, official 4x4 splits (thesis: seed 0, splits 01-10)
  transfer    source run on MNIST split 01 (checkpoint saved), then for seeds 0-2 a frozen
              (Reasoner, shortcut heads, and puzzle head loaded and frozen) and a from-scratch
              arm on FashionMNIST and on MNIST digits 5-8
  severed     Reasoner trained on neutral rather than Grounder-derived evidence, sample set,
              seeds 0-2, with intact controls
  frozen      Reasoner gates frozen at initialisation, sample set, seed 0, with intact control
  collapsed   interval bounds collapsed to points (L = U), sample set, seeds 0-2, with intact
              controls

Usage:
    python HELIX/run_ch6.py joint curriculum
    python HELIX/run_ch6.py joint --seeds 0 --splits 1 2      # a subset
    python HELIX/run_ch6.py transfer --dry-run                # print commands only
"""

import argparse
import subprocess
import sys
from pathlib import Path

BASE = [
    "--grounder-shared-backbone", "full_grid_b",
    "--puzzle-head-arch", "rrn", "--puzzle-aggregate", "mean", "--cell-or", "luk",
    "--coupling-confidence-gating", "--coupling-gate-sharpness", "2.0",
    "--digit-network-arch", "lenet",
    "--convergence-window", "8", "--convergence-threshold", "0.002",
    "--max-epochs", "200",
    "--convergence-patience", "10", "--convergence-eval-delta", "0.005",
    "--convergence-patience-min-epochs", "20",
    "--stage5-teacher", "digits_only",
    "--log-helix-health",
]
JOINT = ["--curriculum-mode", "joint", "--max-epochs-joint", "200", "--joint-apply-coupling-ramp"]

_SPLIT_ROOT = ("tmp/ViSudo-PC/ViSudo-PC_dimension__4_datasets__{ds}_strategy__{st}/dimension__4/"
               "datasets__{ds}/strategy__{st}/strategy__{st}/numTrain__00100/numTest__00100/"
               "numValid__00100/corruptChance__0.50/overlap__0.00")
MNIST = ("HELIX/data/visudo_4x4_mnist_full", _SPLIT_ROOT.format(ds="mnist", st="simple"))
FMNIST = ("HELIX/data/visudo_4x4_fmnist", _SPLIT_ROOT.format(ds="fmnist", st="simple"))
MNIST_5TO8 = ("HELIX/data/visudo_4x4_mnist_transfer", _SPLIT_ROOT.format(ds="mnist", st="transfer"))
SOURCE_CKPT = "runs/helix_transfer_source.pt"


def official(dataset, split):
    data_dir, root = dataset
    return ["--data-dir", data_dir, "--visudo-relative-root", root,
            "--visudo-split-path-must-contain", f"split__{split:02d}"]


def plan(exp, seeds, splits):
    """Yield (run name, extra CLI args) for one experiment."""
    if exp == "joint":
        pairs = [(s, sp) for s in (seeds or [0, 1, 2])
                 for sp in (splits or (range(1, 11) if s == 0 else range(1, 8)))]
        for s, sp in pairs:
            yield f"joint_ramp_split{sp:02d}_seed{s}", official(MNIST, sp) + JOINT + ["--seed", str(s)]
    elif exp == "curriculum":
        for s in seeds or [0]:
            for sp in splits or range(1, 11):
                yield f"curriculum_split{sp:02d}_seed{s}", official(MNIST, sp) + ["--seed", str(s)]
    elif exp == "transfer":
        yield "transfer_source_split01_seed0", official(MNIST, 1) + [
            "--checkpoint-save-path", SOURCE_CKPT, "--seed", "0"]
        frozen = ["--checkpoint-load-path", SOURCE_CKPT, "--transfer-stage1-only",
                  "--freeze-shortcut-heads", "--freeze-puzzle-head", "--freeze-reasoner-gates"]
        for target_name, target in [("mnist5to8", MNIST_5TO8), ("fashionmnist", FMNIST)]:
            for s in seeds or [0, 1, 2]:
                common = official(target, 1) + ["--seed", str(s), "--max-epochs", "100"]
                yield f"transfer_{target_name}_seed{s}_frozen", common + frozen
                yield f"transfer_{target_name}_seed{s}_retrain", common
    elif exp == "severed":
        for s in seeds or [0, 1, 2]:
            yield f"severed_coupling_sample_seed{s}", ["--reasoner-training-neutral-shortcuts", "--seed", str(s)]
            yield f"intact_sample_seed{s}", ["--seed", str(s)]
    elif exp == "frozen":
        for s in seeds or [0]:
            yield f"frozen_reasoner_sample_seed{s}", ["--freeze-reasoner-gates", "--seed", str(s)]
            yield f"intact_sample_seed{s}", ["--seed", str(s)]
    elif exp == "collapsed":
        for s in seeds or [0, 1, 2]:
            yield f"collapsed_bounds_sample_seed{s}", ["--reasoner-force-collapse-bounds", "--seed", str(s)]
            yield f"intact_sample_seed{s}", ["--seed", str(s)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+",
                    choices=["joint", "curriculum", "transfer", "severed", "frozen", "collapsed"])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--splits", type=int, nargs="+")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    Path("runs").mkdir(exist_ok=True)
    done = set()
    for exp in args.experiments:
        for name, extra in plan(exp, args.seeds, args.splits):
            if name in done:  # intact controls are shared between ablations
                continue
            done.add(name)
            cmd = [sys.executable, "-m", "HELIX.main", *BASE, *extra, "--run-name", name]
            if args.no_wandb:
                cmd.append("--no-wandb")
            print(" ".join(cmd), flush=True)
            if args.dry_run:
                continue
            with open(f"runs/{name}.log", "w", encoding="utf-8") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            print(f"  -> exit {rc}, log runs/{name}.log", flush=True)


if __name__ == "__main__":
    main()
