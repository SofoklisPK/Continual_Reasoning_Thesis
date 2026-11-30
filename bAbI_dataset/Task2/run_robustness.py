"""
Robustness check for the top-performing configurations.

Runs the best configuration for v1 and v2 at two epoch budgets, using 5
seeds drawn randomly at launch time (time-based, so different every run).

Conditions (4 total):
    v1  continual + exponential + lukasiewicz + sentence  @ epochs 200
    v1  continual + exponential + lukasiewicz + sentence  @ epochs 500
    v2  continual + exponential + lukasiewicz + sentence  @ epochs 200
    v2  continual + exponential + lukasiewicz + sentence  @ epochs 500

5 seeds x 4 conditions = 20 runs.

Results are saved to results_robustness.json alongside results_comparison.json.
Resumable: if the file already exists and contains a seed set, those same seeds
are reused so interrupted runs can be continued consistently.

Usage:
    python run_robustness.py                    # serial
    python run_robustness.py --workers 4        # parallel
    python run_robustness.py --dry-run          # show seeds + plan
"""

import sys
import os
import time
import json
import random
import argparse
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from bAbI_CR_trainer_task2_softmax import bAbI_Task2_Trainer as TrainerV1
from bAbI_CR_trainer_task2_softmax_v2 import bAbI_Task2_Trainer as TrainerV2

DATA_PATH   = "Data/task_qa2_test_parsed_binaryPredicates.txt"
RESULTS_FILE = "results_robustness.json"
PARTIAL_DIR  = Path("partial_robustness")

N_SEEDS   = 5
N_STORIES = 50

BEST_CONFIG_BASE = {
    "embedding_size":        16,
    "embedding_type":        "random",
    "learning_rate":         0.001,
    "weight_decay":          0.0,
    "hidden_sizes":          [16, 16],
    "datapath":              DATA_PATH,
    "wandb_logging":         False,
    "early_stopping":        False,
    "carrying_layers":       (32, 32, 32, 1),
    "carrying_hidden_sizes": [16, 16],
    # top-config axis choices
    "mode":                  "continual",
    "recall_mode":           "exponential",
    "transport_implication": "lukasiewicz",
    "stage_granularity":     "sentence",
}

CONDITIONS = [
    ("v1", 200),
    ("v1", 500),
    ("v2", 200),
    ("v2", 500),
]

VERSION_MAP = {"v1": TrainerV1, "v2": TrainerV2}


# ---------------------------------------------------------------------------
# Seed management
# ---------------------------------------------------------------------------

# Seeds behind the robustness numbers reported in the thesis (drawn on 2026-05-15).
THESIS_SEEDS = [6282723, 6342032, 7610586, 7717435, 8217517]


def generate_seeds(n: int) -> List[int]:
    """Return the thesis seeds; draw fresh time-based seeds only if more are requested."""
    if n <= len(THESIS_SEEDS):
        return THESIS_SEEDS[:n]
    rng = random.Random(int(time.time() * 1000))
    seeds = set()
    while len(seeds) < n:
        seeds.add(rng.randint(10_000, 9_999_999))
    return sorted(seeds)


def load_or_create_results() -> dict:
    if RESULTS_FILE in os.listdir(".") or Path(RESULTS_FILE).exists():
        with open(RESULTS_FILE) as f:
            data = json.load(f)
        return data
    return {}


def save_results(data: dict):
    with open(RESULTS_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_stories(filepath: str) -> List[str]:
    with open(filepath, encoding="utf-8-sig") as f:
        content = f.read()
    stories, current = [], []
    for line in content.split("\n"):
        ls = line.strip().lstrip("﻿")
        if ls.startswith("1 ") and current:
            stories.append("\n".join(current))
            current = []
        if ls:
            current.append(ls)
    if current:
        stories.append("\n".join(current))
    return stories


def run_one_seed(TrainerClass, config: dict, stories: List[str]) -> dict:
    total_correct = total_qs = 0
    t0 = time.time()
    for story in stories:
        trainer = TrainerClass(config)
        r = trainer.train_story(story)
        total_correct += r["correct"]
        total_qs      += r["total"]
    return {
        "accuracy": total_correct / total_qs if total_qs else 0.0,
        "correct":  total_correct,
        "total":    total_qs,
        "time_s":   time.time() - t0,
    }


def summarise(seed_results: List[dict]) -> dict:
    accs = np.array([r["accuracy"] for r in seed_results])
    return {
        "mean":    float(np.mean(accs)),
        "std":     float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "min":     float(np.min(accs)),
        "max":     float(np.max(accs)),
        "n_seeds": len(seed_results),
    }


# ---------------------------------------------------------------------------
# Per-condition worker (parallel path)
# ---------------------------------------------------------------------------

def _worker(version, epochs, seeds, stories_n, threads_per_worker):
    """Picklable worker. Redirects stdout to a per-condition log file."""
    if threads_per_worker > 0:
        try:
            import torch
            torch.set_num_threads(threads_per_worker)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except Exception:
            pass

    key = f"{version}_e{epochs}"
    PARTIAL_DIR.mkdir(exist_ok=True)
    log_f = open(PARTIAL_DIR / f"{key}.log", "w", encoding="utf-8", buffering=1)
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = log_f
    sys.stderr = log_f
    try:
        print(f"=== worker pid={os.getpid()}  {key}  seeds={seeds} ===")
        TrainerClass = VERSION_MAP[version]
        stories = load_stories(DATA_PATH)[:stories_n]
        t0 = time.time()
        seed_results = []
        for seed in seeds:
            cfg = {**BEST_CONFIG_BASE, "epochs_per_stage": epochs, "seed": seed}
            r = run_one_seed(TrainerClass, cfg, stories)
            seed_results.append(r)
            print(f"  seed={seed}  acc={r['accuracy']:.1%}  {r['time_s']/60:.1f}min")

        summary = summarise(seed_results)
        summary["seed_data"] = {str(s): r for s, r in zip(seeds, seed_results)}
        summary["wall_time_min"] = (time.time() - t0) / 60
        summary["config"] = {"version": version, "epochs": epochs,
                             "seeds": seeds, "stories": stories_n}

        with open(PARTIAL_DIR / f"{key}.json", "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nDONE  mean={summary['mean']:.1%}  std={summary['std']:.1%}  "
              f"({summary['wall_time_min']:.1f} min)")
        return {"key": key, "ok": True,
                "mean": summary["mean"], "std": summary["std"],
                "time_min": summary["wall_time_min"]}
    except Exception as e:
        traceback.print_exc(file=log_f)
        return {"key": key, "ok": False, "error": str(e)}
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        log_f.close()


# ---------------------------------------------------------------------------
# Serial path
# ---------------------------------------------------------------------------

def run_serial(pending, seeds, args):
    t0 = time.time()
    results = load_or_create_results()
    for i, (version, epochs) in enumerate(pending, 1):
        key = f"{version}_e{epochs}"
        print(f"\n[{i}/{len(pending)}] {key}  seeds={seeds}")
        TrainerClass = VERSION_MAP[version]
        stories = load_stories(DATA_PATH)[:args.stories]
        t_cond = time.time()
        seed_results = []
        for seed in seeds:
            cfg = {**BEST_CONFIG_BASE, "epochs_per_stage": epochs, "seed": seed}
            print(f"  seed={seed}...", end=" ", flush=True)
            r = run_one_seed(TrainerClass, cfg, stories)
            seed_results.append(r)
            print(f"acc={r['accuracy']:.1%}  {r['time_s']/60:.1f}min")

        summary = summarise(seed_results)
        summary["seed_data"] = {str(s): r for s, r in zip(seeds, seed_results)}
        summary["wall_time_min"] = (time.time() - t_cond) / 60
        summary["config"] = {"version": version, "epochs": epochs,
                             "seeds": seeds, "stories": args.stories}
        results[key] = summary
        save_results(results)
        print(f"  -> mean={summary['mean']:.1%}  std={summary['std']:.1%}  "
              f"({summary['wall_time_min']:.1f} min)")
        print(f"  Elapsed: {(time.time()-t0)/3600:.1f}h")
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",          type=int, default=1)
    parser.add_argument("--threads-per-worker", type=int, default=-1)
    parser.add_argument("--stories",          type=int, default=N_STORIES)
    parser.add_argument("--dry-run",          action="store_true")
    args = parser.parse_args()

    os.chdir(Path(__file__).parent)
    PARTIAL_DIR.mkdir(exist_ok=True)

    # Load or initialise results; reuse seeds if run was started before
    results = load_or_create_results()
    if "seeds" in results:
        seeds = results["seeds"]
        print(f"Resuming with existing seeds: {seeds}")
    else:
        seeds = generate_seeds(N_SEEDS)
        results["seeds"] = seeds
        results["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save_results(results)
        print(f"Generated seeds: {seeds}")

    # Work out what is already done (partial file or in results)
    done  = {key for key in (f"{v}_e{e}" for v, e in CONDITIONS)
             if key in results and "mean" in results[key]}
    done |= {p.stem for p in PARTIAL_DIR.glob("*.json")}
    pending = [(v, e) for v, e in CONDITIONS
               if f"{v}_e{e}" not in done]

    # Thread cap
    if args.threads_per_worker == -1:
        args.threads_per_worker = (max(1, (os.cpu_count() or 4) // 2 // max(1, args.workers))
                                   if args.workers > 1 else 0)

    epochs_list = sorted({e for _, e in CONDITIONS})
    print(f"\nTop config: continual + exponential + lukasiewicz + sentence")
    print(f"Versions:   v1, v2")
    print(f"Epochs:     {epochs_list}")
    print(f"Seeds (x{len(seeds)}): {seeds}")
    print(f"Stories:    {args.stories}")
    print(f"Workers:    {args.workers}  (threads/worker={args.threads_per_worker})")
    print(f"Total runs: {len(CONDITIONS)} conditions x {len(seeds)} seeds = "
          f"{len(CONDITIONS)*len(seeds)} runs")
    print(f"Already done: {len(done)}  |  Pending: {len(pending)}")

    # Rough time estimate: e200 ~ 65min/condition, e500 ~ 165min/condition (on CPU)
    est = sum(65 if e == 200 else 165 for _, e in pending)
    print(f"Estimated time: ~{est/60:.1f}h sequential  "
          f"-> ~{est/60/max(1,args.workers):.1f}h at {args.workers} worker(s)")

    if args.dry_run or not pending:
        print("\nDry-run. Pending conditions:")
        for v, e in pending:
            print(f"  {v}_e{e}")
        return

    if args.workers <= 1:
        results = run_serial(pending, seeds, args)
    else:
        ctx = mp.get_context("spawn")
        t0  = time.time()
        # Merge any partials before launching
        for p in PARTIAL_DIR.glob("*.json"):
            try:
                with open(p) as f:
                    results[p.stem] = json.load(f)
            except Exception:
                pass
        completed = 0
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            futures = {
                pool.submit(_worker, v, e, seeds, args.stories,
                            args.threads_per_worker): f"{v}_e{e}"
                for v, e in pending
            }
            try:
                for fut in as_completed(futures):
                    key = futures[fut]
                    try:
                        r = fut.result()
                    except Exception as exc:
                        print(f"  [exception {key}] {exc}")
                        completed += 1
                        continue
                    completed += 1
                    elapsed = (time.time() - t0) / 3600
                    if r["ok"]:
                        print(f"[{completed}/{len(pending)}] {key}  "
                              f"mean={r['mean']:.1%}  std={r['std']:.1%}  "
                              f"({r['time_min']:.1f} min)  [{elapsed:.1f}h elapsed]")
                        # merge partial into results
                        pf = PARTIAL_DIR / f"{key}.json"
                        if pf.exists():
                            with open(pf) as f:
                                results[key] = json.load(f)
                    else:
                        print(f"[{completed}/{len(pending)}] FAIL {key}: {r['error']}")
                    save_results(results)
            except KeyboardInterrupt:
                print("\n[interrupt] cancelling pending; in-flight workers will finish.")
                pool.shutdown(wait=True, cancel_futures=True)
                save_results(results)
                raise

    # Final summary table
    print(f"\n{'='*60}")
    print("ROBUSTNESS CHECK — top config (continual+exp+luk+sent)")
    print(f"{'='*60}")
    print(f"{'Condition':<16} {'Epochs':>6} {'Mean':>8} {'+-Std':>7} {'Min':>7} {'Max':>7}")
    print("-" * 60)
    for v, e in CONDITIONS:
        key = f"{v}_e{e}"
        d = results.get(key, {})
        if "mean" in d:
            print(f"{key:<16} {e:>6} {d['mean']:>8.1%} {d['std']:>7.1%} "
                  f"{d['min']:>7.1%} {d['max']:>7.1%}")
        else:
            print(f"{key:<16} {e:>6}   (not complete)")

    print(f"\nSeeds used: {results.get('seeds', seeds)}")
    print(f"Full results in {RESULTS_FILE}")


if __name__ == "__main__":
    main()
