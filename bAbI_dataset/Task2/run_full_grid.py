"""
bAbI Task 2 - Full 36-condition factorial grid (CR axis interaction study).

Five axes of variation, two mode-conditional:

    Carrying formulation  v     : v1 (sigmoid) | v2 (softmax)
    Transport implication impl  : reich        | luk
    Stage granularity     gran  : sent         | seg            (naive/continual only)
    Training mode         mode  : baseline | naive | continual
    Rehearsal weighting   recall: uniform | linear | exponential (continual only)

Cell count:

    baseline  : v x impl                 =  4
    naive     : v x impl x gran          =  8
    continual : v x impl x gran x recall = 24
                                          ----
                                           36 conditions  x 5 seeds = 180 runs

Parallelism
-----------
Conditions are independent: each runs 5 seeds x 50 stories sequentially within
itself but does not share state with any other condition. With --workers N,
N conditions run concurrently in separate processes (multiprocessing 'spawn',
required on Windows + CUDA). Estimated wall-clock at the reference protocol:

    workers=1   ~37 h  (sequential)
    workers=4   ~9 h
    workers=8   ~4.5 h
    workers=12  ~3 h

The trainer is tiny (embedding 16, hidden [16,16]); GPU memory is not the
bottleneck. CPU oversubscription is: PyTorch defaults to ALL cores per
process, so N workers x all-cores collide and run slower than serial. The
runner caps each worker's intra-op threads via --threads-per-worker (default
auto: physical_cores // workers, min 1). Total effective threads ~=
workers x threads-per-worker; aim for <= physical core count.

For an RTX 4090 + 24 physical cores (this machine): start with --workers 8
(auto-threads = 3); push to --workers 12 (auto-threads = 2) if the GPU still
has headroom and you have not saturated kernel-launch throughput.

Output
------
Each condition writes:

    partial_results/{key}.json    final summary for that cell
    partial_results/{key}.log     full per-seed log (only in parallel mode)

After each condition completes, partial files are consolidated into
results_comparison.json (the canonical output). The 5 legacy v1 keys are
recognised under their pre-refactor names; partial files take precedence
if both exist.

Key naming scheme:

    baseline : {v}_baseline_{impl}
    naive    : {v}_naive_{impl}_{gran}
    continual: {v}_continual_{recall}_{impl}_{gran}

Trainer prerequisites
---------------------
Both trainers must accept these new config keys (wire them in BEFORE launch):

    config["transport_implication"] : "reichenbach" | "lukasiewicz"
    config["stage_granularity"]     : "sentence" | "where_is_segment"

Without these, every cell will reproduce the existing reich+sent results.

Usage
-----
    python run_full_grid.py                              # serial, full grid
    python run_full_grid.py --workers 8                  # 8-way parallel (recommended for this machine)
    python run_full_grid.py --workers 8 --threads-per-worker 3  # explicit thread cap
    python run_full_grid.py --dry-run                    # plan only
    python run_full_grid.py --consolidate-only           # merge partials -> JSON
    python run_full_grid.py --versions v2 --workers 8    # only v2 cells
    python run_full_grid.py --conditions v2_continual_exponential_luk_seg

Safe to interrupt with Ctrl+C; in-flight workers complete, pending are cancelled,
and progress is preserved in partial_results/ + results_comparison.json.
"""

import sys
import os
import time
import json
import argparse
import itertools
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from bAbI_CR_trainer_task2_softmax import bAbI_Task2_Trainer as TrainerV1
from bAbI_CR_trainer_task2_softmax_v2 import bAbI_Task2_Trainer as TrainerV2

DATA_PATH = "Data/task_qa2_test_parsed_binaryPredicates.txt"
RESULTS_FILE = "results_comparison.json"
PARTIAL_DIR = Path("partial_results")

SEEDS = [42, 123, 456, 789, 1024]
DEFAULT_STORIES = 50
DEFAULT_EPOCHS = 200

BEST_CONFIG_BASE = {
    "embedding_size": 16,
    "embedding_type": "random",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "hidden_sizes": [16, 16],
    "datapath": DATA_PATH,
    "wandb_logging": False,
    "early_stopping": False,
    "carrying_layers": (32, 32, 32, 1),       # v1-specific
    "carrying_hidden_sizes": [16, 16],        # v2-specific
}

VERSIONS = ["v1", "v2"]
IMPLICATIONS = ["reich", "luk"]
GRANULARITIES = ["sent", "seg"]
RECALLS = ["uniform", "linear", "exponential"]

IMPLICATION_MAP = {"reich": "reichenbach", "luk": "lukasiewicz"}
GRANULARITY_MAP = {"sent": "sentence", "seg": "where_is_segment"}

# Legacy keys from the prior overnight run (implicit reich + sent).
LEGACY_ALIASES = {
    "v1_baseline_reich":                   "v1_baseline",
    "v1_naive_reich_sent":                 "v1_naive",
    "v1_continual_uniform_reich_sent":     "v1_continual_uniform",
    "v1_continual_linear_reich_sent":      "v1_continual_linear",
    "v1_continual_exponential_reich_sent": "v1_continual_exponential",
}

TIME_ESTIMATE_MIN = {"baseline": 7.5, "naive": 65.0, "continual": 70.0}


# ----------------------------------------------------------------------------
# Hardware probing & thread-cap heuristics
# ----------------------------------------------------------------------------
def _physical_core_count() -> int:
    """Best-effort physical core count. Falls back to os.cpu_count() // 2."""
    try:
        import psutil  # type: ignore
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    logical = os.cpu_count() or 1
    # Heuristic: assume SMT, half of logical cores are physical.
    return max(1, logical // 2)


def auto_threads_per_worker(workers: int) -> int:
    """Per-worker intra-op thread cap so total threads <= physical cores."""
    if workers <= 1:
        return 0  # 0 means 'leave torch default' (single process: use all cores)
    physical = _physical_core_count()
    return max(1, physical // workers)


def probe_hardware() -> dict:
    info = {
        "cpu_logical":  os.cpu_count() or 1,
        "cpu_physical": _physical_core_count(),
        "ram_gb":       None,
        "cuda":         False,
        "gpus":         [],
        "torch_version": None,
    }
    try:
        import psutil  # type: ignore
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        import torch  # type: ignore
        info["torch_version"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append({
                "name": p.name,
                "vram_gb": round(p.total_memory / 1e9, 1),
                "sms": p.multi_processor_count,
            })
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------------
# Grid enumeration & filtering
# ----------------------------------------------------------------------------
def make_conditions() -> List[Tuple[str, dict]]:
    conds = []
    for v, impl in itertools.product(VERSIONS, IMPLICATIONS):
        key = f"{v}_baseline_{impl}"
        conds.append((key, dict(v=v, mode="baseline", recall=None,
                                impl=impl, gran=None)))
    for v, impl, gran in itertools.product(VERSIONS, IMPLICATIONS, GRANULARITIES):
        key = f"{v}_naive_{impl}_{gran}"
        conds.append((key, dict(v=v, mode="naive", recall=None,
                                impl=impl, gran=gran)))
    for v, impl, gran, rec in itertools.product(
        VERSIONS, IMPLICATIONS, GRANULARITIES, RECALLS
    ):
        key = f"{v}_continual_{rec}_{impl}_{gran}"
        conds.append((key, dict(v=v, mode="continual", recall=rec,
                                impl=impl, gran=gran)))
    return conds


def filter_conditions(conds, args):
    out = []
    for key, c in conds:
        if c["v"] not in args.versions: continue
        if c["mode"] not in args.modes: continue
        if c["impl"] not in args.implications: continue
        if c["gran"] is not None and c["gran"] not in args.granularities: continue
        if c["recall"] is not None and c["recall"] not in args.recalls: continue
        if args.conditions and key not in args.conditions: continue
        out.append((key, c))
    return out


# ----------------------------------------------------------------------------
# Persistence (partial files + consolidation)
# ----------------------------------------------------------------------------
def partial_path(key: str) -> Path:
    return PARTIAL_DIR / f"{key}.json"


def log_path(key: str) -> Path:
    return PARTIAL_DIR / f"{key}.log"


def load_results_file() -> dict:
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return {}


def load_partial_results() -> dict:
    out = {}
    if PARTIAL_DIR.exists():
        for p in PARTIAL_DIR.glob("*.json"):
            try:
                with open(p) as f:
                    out[p.stem] = json.load(f)
            except json.JSONDecodeError:
                print(f"[warn] could not parse {p}, skipping")
    return out


def consolidate() -> dict:
    """Merge results_file + all partial files; write back; return merged dict."""
    base = load_results_file()
    for key, data in load_partial_results().items():
        base[key] = data
    with open(RESULTS_FILE, "w") as f:
        json.dump(base, f, indent=2)
    return base


def already_done(key: str, results: dict) -> bool:
    if key in results:
        return True
    legacy = LEGACY_ALIASES.get(key)
    if legacy is not None and legacy in results:
        return True
    if partial_path(key).exists():
        return True
    return False


# ----------------------------------------------------------------------------
# Data + training helpers
# ----------------------------------------------------------------------------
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


def run_on_stories(TrainerClass, config: dict, stories: List[str]) -> dict:
    total_correct, total_qs = 0, 0
    t0 = time.time()
    for story in stories:
        trainer = TrainerClass(config)
        r = trainer.train_story(story)
        total_correct += r["correct"]
        total_qs += r["total"]
    return {
        "accuracy": total_correct / total_qs if total_qs else 0.0,
        "correct": total_correct,
        "total": total_qs,
        "time_s": time.time() - t0,
        "stories": len(stories),
    }


def summarise_seeds(seed_results: List[dict]) -> dict:
    accs = np.array([r["accuracy"] for r in seed_results])
    return {
        "mean": float(np.mean(accs)),
        "std":  float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "min":  float(np.min(accs)),
        "max":  float(np.max(accs)),
        "n_seeds": len(seed_results),
        "total_questions": seed_results[0]["total"] if seed_results else 0,
        "stories": seed_results[0]["stories"] if seed_results else 0,
    }


# ----------------------------------------------------------------------------
# Core run logic (shared by serial and parallel paths)
# ----------------------------------------------------------------------------
def _build_config(descriptor: dict, seed: int, epochs: int) -> dict:
    return {
        **BEST_CONFIG_BASE,
        "epochs_per_stage": epochs,
        "seed": seed,
        "mode": descriptor["mode"],
        "recall_mode": descriptor["recall"] or "uniform",
        "transport_implication": IMPLICATION_MAP[descriptor["impl"]],
        "stage_granularity": (GRANULARITY_MAP[descriptor["gran"]]
                              if descriptor["gran"] is not None
                              else "sentence"),
    }


def _run_condition_core(key, descriptor, stories_n, epochs, seeds, data_path,
                        say=print) -> dict:
    """Run all seeds for one condition; write the partial JSON; return summary."""
    version_map = {"v1": TrainerV1, "v2": TrainerV2}
    TrainerClass = version_map[descriptor["v"]]
    stories = load_stories(data_path)[:stories_n]

    t0 = time.time()
    seed_results = []
    for seed in seeds:
        cfg = _build_config(descriptor, seed, epochs)
        say(f"  Seed {seed} ...")
        r = run_on_stories(TrainerClass, cfg, stories)
        seed_results.append(r)
        say(f"    acc={r['accuracy']:.1%}  ({r['time_s']/60:.1f} min)")

    summary = summarise_seeds(seed_results)
    summary["conditions"] = {
        "version":     descriptor["v"],
        "mode":        descriptor["mode"],
        "recall":      descriptor["recall"],
        "implication": descriptor["impl"],
        "granularity": descriptor["gran"],
        "epochs":      epochs,
    }
    summary["seed_data"] = {str(s): r for s, r in zip(seeds, seed_results)}
    summary["wall_time_min"] = (time.time() - t0) / 60

    PARTIAL_DIR.mkdir(exist_ok=True)
    with open(partial_path(key), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def _worker_run(key, descriptor, stories_n, epochs, seeds, data_path,
                threads_per_worker=0):
    """Picklable worker entry point. Caps torch threading, redirects stdout."""
    # CRITICAL: cap torch threads BEFORE any tensor op. set_num_interop_threads
    # in particular must be called before any parallel work or it raises.
    if threads_per_worker and threads_per_worker > 0:
        try:
            import torch  # type: ignore
            torch.set_num_threads(threads_per_worker)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass  # already initialised in this process
        except Exception:
            pass

    PARTIAL_DIR.mkdir(exist_ok=True)
    log_f = open(log_path(key), "w", encoding="utf-8", buffering=1)
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = log_f
    sys.stderr = log_f
    try:
        print(f"=== worker pid={os.getpid()} key={key} ===")
        print(f"descriptor: {descriptor}")
        print(f"stories={stories_n}  epochs={epochs}  seeds={seeds}")
        print(f"threads_per_worker={threads_per_worker}")
        print()
        summary = _run_condition_core(key, descriptor, stories_n, epochs,
                                      seeds, data_path, say=print)
        print(f"\nDONE  mean={summary['mean']:.1%}  std={summary['std']:.1%}  "
              f"({summary['wall_time_min']:.1f} min)")
        return {
            "key": key, "ok": True,
            "mean": summary["mean"], "std": summary["std"],
            "time_min": summary["wall_time_min"],
        }
    except Exception as e:
        traceback.print_exc(file=log_f)
        return {"key": key, "ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        log_f.close()


# ----------------------------------------------------------------------------
# Serial and parallel drivers
# ----------------------------------------------------------------------------
def run_serial(pending, args):
    t_grid = time.time()
    for i, (key, c) in enumerate(pending, 1):
        print(f"\n{'='*72}")
        print(f"[{i}/{len(pending)}] {key}")
        print(f"  v={c['v']}  mode={c['mode']}  recall={c['recall']}  "
              f"impl={c['impl']}  gran={c['gran']}")
        print(f"{'='*72}")
        try:
            summary = _run_condition_core(
                key, c, args.stories, args.epochs, SEEDS, DATA_PATH, say=print
            )
            elapsed_h = (time.time() - t_grid) / 3600
            remaining = sum(TIME_ESTIMATE_MIN[cc["mode"]]
                            for _, cc in pending[i:]) / 60
            print(f"  -> mean={summary['mean']:.1%}  std={summary['std']:.1%}  "
                  f"({summary['wall_time_min']:.1f} min)")
            print(f"  Progress: {i}/{len(pending)}  "
                  f"{elapsed_h:.1f}h elapsed  ~{remaining:.1f}h remaining")
            consolidate()
        except Exception as e:
            traceback.print_exc()
            print(f"FAILED {key}: {e}")


def run_parallel(pending, args):
    ctx = mp.get_context("spawn")
    t_grid = time.time()
    print(f"\nLaunching {args.workers} workers (spawn).")
    print(f"Threads/worker:    {args.threads_per_worker}  "
          f"(total intra-op threads ~= {args.workers * max(1, args.threads_per_worker)})")
    print(f"Per-condition logs: {PARTIAL_DIR}/<key>.log")
    print(f"Tail live: Get-Content -Wait -Tail 30 {PARTIAL_DIR}/<key>.log")

    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futures = {
            pool.submit(_worker_run, key, desc, args.stories, args.epochs,
                        SEEDS, DATA_PATH, args.threads_per_worker): key
            for key, desc in pending
        }
        try:
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    print(f"  [exception {key}] {type(e).__name__}: {e}")
                    completed += 1
                    continue
                completed += 1
                elapsed_h = (time.time() - t_grid) / 3600
                if r["ok"]:
                    print(f"[{completed}/{len(pending)}] OK   {key}  "
                          f"mean={r['mean']:.1%}  std={r['std']:.1%}  "
                          f"({r['time_min']:.1f} min)  "
                          f"[{elapsed_h:.1f}h elapsed]")
                else:
                    print(f"[{completed}/{len(pending)}] FAIL {key}  "
                          f"{r['error']}  (see {log_path(key)})")
                consolidate()
        except KeyboardInterrupt:
            print("\n[interrupt] cancelling pending futures; "
                  "in-flight workers will finish.")
            pool.shutdown(wait=True, cancel_futures=True)
            consolidate()
            raise


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",  type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--stories", type=int, default=DEFAULT_STORIES)
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel worker processes (1 = serial)")
    parser.add_argument("--threads-per-worker", type=int, default=-1,
                        help="Cap each worker's torch intra-op threads. "
                             "-1 (default) = auto (physical_cores // workers). "
                             "0 = leave torch default (use all cores). "
                             "Ignored when --workers <= 1.")
    parser.add_argument("--print-hw", action="store_true",
                        help="Print detected hardware and exit")
    parser.add_argument("--versions",      nargs="+", default=VERSIONS, choices=VERSIONS)
    parser.add_argument("--modes",         nargs="+",
                        default=["baseline", "naive", "continual"],
                        choices=["baseline", "naive", "continual"])
    parser.add_argument("--implications",  nargs="+", default=IMPLICATIONS, choices=IMPLICATIONS)
    parser.add_argument("--granularities", nargs="+", default=GRANULARITIES, choices=GRANULARITIES)
    parser.add_argument("--recalls",       nargs="+", default=RECALLS, choices=RECALLS)
    parser.add_argument("--conditions",    nargs="+", default=None,
                        help="Exact condition keys (overrides axis filters)")
    parser.add_argument("--dry-run",          action="store_true")
    parser.add_argument("--consolidate-only", action="store_true",
                        help="Merge partial_results/ into results_comparison.json and exit")
    args = parser.parse_args()

    os.chdir(Path(__file__).parent)
    PARTIAL_DIR.mkdir(exist_ok=True)

    hw = probe_hardware()
    gpu_desc = (", ".join(f"{g['name']} {g['vram_gb']}GB" for g in hw["gpus"])
                if hw["gpus"] else "CPU only")
    print(f"Hardware: {hw['cpu_physical']} physical cores "
          f"({hw['cpu_logical']} logical), "
          f"RAM {hw['ram_gb']} GB, "
          f"torch {hw['torch_version']}, CUDA={hw['cuda']}, "
          f"GPU: {gpu_desc}")

    if args.print_hw:
        return

    if args.consolidate_only:
        merged = consolidate()
        print(f"Consolidated {len(merged)} entries into {RESULTS_FILE}.")
        return

    # Resolve auto thread-cap. Only meaningful for workers > 1.
    if args.threads_per_worker == -1:
        args.threads_per_worker = (auto_threads_per_worker(args.workers)
                                   if args.workers > 1 else 0)
    if args.workers > 1 and args.threads_per_worker > 0:
        total = args.workers * args.threads_per_worker
        if total > hw["cpu_physical"]:
            print(f"[warn] workers x threads = {total} exceeds physical cores "
                  f"({hw['cpu_physical']}); expect oversubscription.")

    results = consolidate()  # merge any pre-existing partials up front
    all_conds = make_conditions()
    filtered = filter_conditions(all_conds, args)
    pending = [(k, c) for k, c in filtered if not already_done(k, results)]
    skipped = [(k, c) for k, c in filtered if     already_done(k, results)]

    total_min_serial = sum(TIME_ESTIMATE_MIN[c["mode"]] for _, c in pending)
    total_h_parallel = total_min_serial / 60 / max(1, args.workers)

    print(f"Full grid:        {len(all_conds)} conditions")
    print(f"After filters:    {len(filtered)}")
    print(f"  Already done:   {len(skipped)}")
    print(f"  Pending:        {len(pending)}")
    print(f"Workers:          {args.workers}  "
          f"(threads/worker={args.threads_per_worker})")
    print(f"Estimated time:   {total_min_serial/60:.1f} h sequential  ->  "
          f"~{total_h_parallel:.1f} h at {args.workers} worker(s)")
    print(f"Stories: {args.stories}   Epochs/stage: {args.epochs}   Seeds: {SEEDS}")
    print(f"Results file:     {RESULTS_FILE}")
    print(f"Partial dir:      {PARTIAL_DIR}/")

    if args.dry_run or not pending:
        print(f"\n{'='*72}\nPENDING\n{'='*72}")
        for k, c in pending:
            print(f"  {k:<56} ({TIME_ESTIMATE_MIN[c['mode']]:.0f} min)")
        if skipped:
            print(f"\n{'='*72}\nALREADY DONE\n{'='*72}")
            for k, c in skipped:
                alias = LEGACY_ALIASES.get(k)
                tag = f"  (legacy key: {alias})" if alias and alias in results else ""
                partial = "  (partial file)" if partial_path(k).exists() else ""
                print(f"  {k}{tag}{partial}")
        if args.dry_run or not pending:
            return

    if args.workers <= 1:
        run_serial(pending, args)
    else:
        run_parallel(pending, args)

    merged = consolidate()
    print(f"\n{'='*72}")
    print(f"Grid complete. {len(merged)} total entries in {RESULTS_FILE}.")
    print(f"{'='*72}")


if __name__ == "__main__":
    main()
