# -*- coding: utf-8 -*-
"""
CLE4EVR significance test on the decode-clean metric only (E5 / paper gate G2).

Why this script exists: cle4evr_significance.py (E-CLE-1) tested the MEAN of
color_acc_test / shape_acc_test / object_acc_test. The colour and shape keys in
the archived W&B summaries carry the pre-fix exact-match metric decode (bug A2,
corrected 2026-07 — see CLE4EVR_BUGFIX_AND_RERUN_HANDOFF.md Part A2): every
"both" pair (~52% of positives) was scored as a false positive for the two
relational predicates. The same-object keys used a consistent decode throughout
and are certified clean (handoff Part B). This script therefore re-runs the
baseline-vs-CR comparison on object_acc_test and object_f1_test only.

Second correction: the original run used Wilcoxon signed-rank whenever group
sizes matched (72 vs 72), pairing values by API list order. The archived
configs show wall-clock seeds (seed = int(time.time())), so runs were never
seed-matched across conditions and that pairing was spurious. Mann-Whitney U
(unpaired) is used here, as the original script's own docstring recommends
for unmatched groups. A config-cell-matched Wilcoxon (pairing per-cell means
on the shared epochs x lr x batch grid) is reported as a robustness check.

Data source: the local W&B archive (CLE4EVR/wandb/[offline-]run-*/files/, written by run_middle_up_grid.py), filtered to
wandb_project == CLE4EVR_MiddleUp_new_metrics — no network or login needed.

Usage (from CLE4EVR/):
    python cle4evr_significance_object_only.py
Output: cle4evr_significance_object_only_results.csv + console table.
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

try:
    from scipy.stats import mannwhitneyu, wilcoxon
except ImportError:
    sys.exit("scipy not found — activate the repo venv first.")

WANDB_DIR = Path(__file__).resolve().parent / "wandb"
PROJECT = "CLE4EVR_MiddleUp_new_metrics"
METRICS = {"accuracy": "object_acc_test", "f1": "object_f1_test"}
CELL_KEYS = ("epochs_per_stage", "learning_rate", "batch_size")


def load_records() -> list[dict]:
    records = []
    for run_dir in sorted(WANDB_DIR.glob("*run-*/files")):
        cfg_path = run_dir / "config.yaml"
        summ_path = run_dir / "wandb-summary.json"
        if not (cfg_path.exists() and summ_path.exists()):
            continue
        cfg_raw = yaml.safe_load(cfg_path.read_text())
        cfg = {k: (v.get("value") if isinstance(v, dict) else v)
               for k, v in cfg_raw.items() if k != "_wandb"}
        if cfg.get("wandb_project") != PROJECT:
            continue
        summary = json.loads(summ_path.read_text())
        rec = {"mode": cfg.get("mode"),
               **{k: cfg.get(k) for k in CELL_KEYS},
               "recall_mode": cfg.get("recall_mode"),
               "seed": cfg.get("seed")}
        ok = True
        for name, key in METRICS.items():
            val = summary.get(key)
            if val is None:
                ok = False
                break
            rec[name] = float(val)
        if ok and rec["mode"]:
            records.append(rec)
    return records


def mann_whitney(base_vals, cr_vals, n_comparisons):
    stat, p = mannwhitneyu(base_vals, cr_vals, alternative="two-sided")
    p_corr = min(1.0, p * n_comparisons)
    return stat, p, p_corr


def cell_matched_wilcoxon(base_recs, cr_recs, metric):
    """Robustness check: pair per-config-cell means on the shared grid."""
    def cell_means(recs):
        cells = defaultdict(list)
        for r in recs:
            cells[tuple(r[k] for k in CELL_KEYS)].append(r[metric])
        return {c: statistics.mean(v) for c, v in cells.items()}

    bm, cm = cell_means(base_recs), cell_means(cr_recs)
    shared = sorted(set(bm) & set(cm))
    if len(shared) < 5:
        return None, None, len(shared)
    b = [bm[c] for c in shared]
    c = [cm[c] for c in shared]
    try:
        stat, p = wilcoxon(b, c, alternative="two-sided")
    except ValueError:  # all differences zero
        return None, None, len(shared)
    return stat, p, len(shared)


def trim_to_grid(by_mode: dict, replicates: int = 3) -> dict:
    """
    The designed grid is 24 config cells x 3 replicates = 72 runs per mode.
    The archive contains 6 accidental duplicate runs of cell
    (epochs=20, lr=0.001, bs=64) for baseline and naive; all six carry the
    identical degenerate outcome (acc=0.7315, F1=0), so which three are kept
    is immaterial. Trimming reproduces the thesis-reported baseline mean
    (78.48%), so the trimmed population is the canonical one.
    """
    trimmed = {}
    for mode, runs in by_mode.items():
        cells = defaultdict(list)
        for r in runs:
            cells[tuple(r[k] for k in CELL_KEYS)].append(r)
        trimmed[mode] = [r for rs in cells.values()
                         for r in sorted(rs, key=lambda x: x["seed"] or 0)[:replicates]]
    return trimmed


def main():
    records = load_records()
    by_mode_all = defaultdict(list)
    for r in records:
        by_mode_all[r["mode"]].append(r)

    print(f"Loaded {len(records)} runs from local archive ({PROJECT}):")
    for mode, runs in sorted(by_mode_all.items()):
        print(f"  {mode}: {len(runs)} runs")

    by_mode = trim_to_grid(by_mode_all)
    print("\nAfter trimming duplicate cells to the designed 3 replicates "
          "(primary analysis; untrimmed reported as sensitivity):")
    for mode, runs in sorted(by_mode.items()):
        print(f"  {mode}: {len(runs)} runs")

    if "baseline" not in by_mode:
        sys.exit("No baseline runs found.")

    base = by_mode["baseline"]
    cr_conds = {m: v for m, v in by_mode.items() if m != "baseline"}
    n_comp = len(cr_conds)
    print(f"\nBonferroni alpha_corrected = 0.05 / {n_comp} = {0.05 / n_comp:.4f}")
    print("Primary test: Mann-Whitney U (unpaired; wall-clock seeds are unmatched "
          "across conditions, so the original list-order Wilcoxon pairing was spurious).")

    rows = []
    for metric in METRICS:
        b_vals = [r[metric] for r in base]
        b_mean = statistics.mean(b_vals)
        b_sd = statistics.stdev(b_vals)
        print(f"\n=== {metric.upper()} (object-level only, decode-clean) ===")
        print(f"  baseline: n={len(b_vals)}  mean={b_mean:.4f}  sd={b_sd:.4f}")
        for cond, cr in sorted(cr_conds.items()):
            c_vals = [r[metric] for r in cr]
            c_mean = statistics.mean(c_vals)
            c_sd = statistics.stdev(c_vals)
            stat, p, p_corr = mann_whitney(b_vals, c_vals, n_comp)
            w_stat, w_p, n_cells = cell_matched_wilcoxon(base, cr, metric)
            reject = p_corr < 0.05
            direction = "CR lower" if c_mean < b_mean else "CR higher"
            print(f"  {cond:<15} n={len(c_vals):>3} mean={c_mean:.4f} sd={c_sd:.4f} "
                  f"delta={c_mean - b_mean:+.4f} ({direction})  "
                  f"MWU stat={stat:.1f} p={p:.2e} p_corr={p_corr:.2e} reject={reject}")
            if w_p is not None:
                print(f"  {'':<15} robustness: cell-matched Wilcoxon over {n_cells} "
                      f"shared config cells: p={w_p:.4f}")
            # Sensitivity: untrimmed populations (75 baseline/naive runs)
            bu = [r[metric] for r in by_mode_all["baseline"]]
            cu = [r[metric] for r in by_mode_all[cond]]
            _, pu, pu_corr = mann_whitney(bu, cu, n_comp)
            print(f"  {'':<15} sensitivity (untrimmed n={len(bu)}v{len(cu)}): "
                  f"p={pu:.2e} p_corr={pu_corr:.2e}")
            rows.append({
                "cr_condition": cond, "metric": metric,
                "n_baseline": len(b_vals), "n_cr": len(c_vals),
                "baseline_mean": round(b_mean, 4), "baseline_sd": round(b_sd, 4),
                "cr_mean": round(c_mean, 4), "cr_sd": round(c_sd, 4),
                "delta": round(c_mean - b_mean, 4),
                "test_used": "mann_whitney_u",
                "stat": round(stat, 4), "p_value": p,
                "p_corrected": p_corr, "reject_null": reject,
                "cellmatched_wilcoxon_p": (round(w_p, 6) if w_p is not None else None),
                "n_shared_cells": n_cells,
            })

    out = Path(__file__).resolve().parent / "cle4evr_significance_object_only_results.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
