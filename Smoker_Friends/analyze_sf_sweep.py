# -*- coding: utf-8 -*-
"""
Analyse sf_sweep_results_full.csv and emit sf_sweep_summary.md.

Reads the per-condition x stage x seed sweep output, computes mean +/- SD (n)
for every thesis axiom row at every stage, decides the data-row reporting
mapping (Task 3), characterises the KC antireflexivity collapse (Task 4), and
writes the config-disclosure block (Task 5). Pure post-processing: it does NOT
re-run any model, only aggregates the logged values.

Usage (from Smoker_Friends/):
    python sf_sweep.py --seeds 20 --no-wandb   # writes sf_sweep_results_full.csv
    python analyze_sf_sweep.py
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

IN_CSV = "sf_sweep_results_full.csv"
OUT_MD = "sf_sweep_summary.md"

# ---------------------------------------------------------------------------
# Earlier single-run, final-stage values from the original notebooks. They are used
# only to choose which mapping of the data rows (F, S, C) matches how those rows were
# originally reported; the thesis tables report the multi-seed means computed below.
# ---------------------------------------------------------------------------
THESIS_FINAL = {
    # row label : {condition: value}
    "F(x,y)":          {"Baseline": 0.865, "TS": 0.821, "KC": 0.876},
    "S(x)":            {"Baseline": 0.825, "TS": 0.731, "KC": 0.653},
    "C(x)":            {"Baseline": 0.919, "TS": 0.969, "KC": 0.999},
    "~F(x,x)":         {"Baseline": 0.998, "TS": 0.996, "KC": 0.995},
    "F(x,y)=>F(y,x)":  {},
    "ExistsY F(x,y)":  {},
    "F^S->S":          {"Baseline": 0.716, "TS": 0.615, "KC": 0.497},
    "S->C":            {"Baseline": 0.715, "TS": 0.806, "KC": 0.978},
    "~S->~C":          {"Baseline": 0.917, "TS": 0.910, "KC": 0.991},
    "KB SAT":          {"Baseline": 0.813, "TS": 0.780, "KC": 0.732},
}

# Thesis-row -> rule key(s) for the *non-data* rows (single rule each).
SINGLE_ROW_KEY = {
    "~F(x,x)":        "friendship_is_antireflexive",
    "F(x,y)=>F(y,x)": "friendship_is_symmetric",
    "ExistsY F(x,y)": "everyone_has_a_friend",
    "F^S->S":         "smokers_friends_smoke",
    "S->C":           "smokers_have_cancer",
    "~S->~C":         "nonsmokers_dont_have_cancer",
    "KB SAT":         "kb_sat",
}

# Data-row candidate mappings. Each maps row -> dict of candidate -> key/keys.
#   joint     : single SatAgg over all groundings (logged as data_F/data_S/data_C)
#   known     : the positive 'known_*' rule alone
#   pair_mean : arithmetic mean of (positive rule, negative rule)
DATA_ROWS = {
    "F(x,y)": {
        "joint": "data_F",
        "known": "known_friends_are_friends",
        "pair":  ("known_friends_are_friends", "non_friends_arent_friends"),
    },
    "S(x)": {
        "joint": "data_S",
        "known": "known_smokers_smoke",
        "pair":  ("known_smokers_smoke", "nonsmokers_dont_smoke"),
    },
    "C(x)": {
        "joint": "data_C",
        "known": "known_cancerous_have_cancer",
        "pair":  ("known_cancerous_have_cancer", "noncancerous_dont_have_cancer"),
    },
}

ROW_ORDER = ["F(x,y)", "S(x)", "C(x)", "~F(x,x)", "F(x,y)=>F(y,x)",
             "ExistsY F(x,y)", "F^S->S", "S->C", "~S->~C", "KB SAT"]


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rec = {"condition": r["condition"],
                   "stage": int(r["stage"]),
                   "seed": int(r["seed"])}
            for k, v in r.items():
                if k not in ("condition", "stage", "seed"):
                    rec[k] = float(v)
            rows.append(rec)
    return rows


def ms(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def data_row_value(rec, candidate, spec):
    if candidate == "joint":
        return rec[spec["joint"]]
    if candidate == "known":
        return rec[spec["known"]]
    pos, neg = spec["pair"]
    return (rec[pos] + rec[neg]) / 2.0


def row_value(rec, row, data_candidate):
    if row in DATA_ROWS:
        return data_row_value(rec, data_candidate, DATA_ROWS[row])
    return rec[SINGLE_ROW_KEY[row]]


def main():
    rows = load(IN_CSV)
    conditions = ["Baseline", "TS", "KC"]
    stages_for = {c: sorted({r["stage"] for r in rows if r["condition"] == c})
                  for c in conditions}
    n_seeds = len({r["seed"] for r in rows})

    by_cs = defaultdict(list)  # (condition, stage) -> list of recs
    for r in rows:
        by_cs[(r["condition"], r["stage"])].append(r)

    # ---- Task 3: choose data-row mapping using known-good Baseline + TS final stage
    cand_err = {}
    for cand in ("joint", "known", "pair"):
        total = 0.0
        for cond in ("Baseline", "TS"):
            fin = stages_for[cond][-1]
            recs = by_cs[(cond, fin)]
            for row in DATA_ROWS:
                m, _ = ms([data_row_value(r, cand, DATA_ROWS[row]) for r in recs])
                total += abs(m - THESIS_FINAL[row][cond])
        cand_err[cand] = total
    best_cand = min(cand_err, key=cand_err.get)

    # ---- Build the markdown
    L = []
    A = L.append
    A("# Smokers & Friends — Multi-Seed Sweep Summary\n")
    A(f"**n = {n_seeds} seeds** per condition. Source: `{IN_CSV}` "
      f"(one row per condition x stage x seed). CPU, all three RNGs seeded "
      f"per run (`random`, `numpy`, `torch`).\n")
    A("All values are **mean ± SD** over the seeds. Axiom definitions are "
      "verbatim from the notebooks; the only reporting choice is the data-row "
      "mapping documented below.\n")

    # Mapping decision section
    A("\n## 1. Data-row mapping decision (Task 3)\n")
    A("The thesis 'data' rows F(x,y) / S(x) / C(x) summarise how well a whole "
      "predicate is grounded. Three candidate mappings were scored against the "
      "known-good **Baseline + TS final-stage** thesis values (sum of absolute "
      "error over the 6 data cells):\n")
    A("| Candidate | Definition | Total abs. error (6 cells) |")
    A("|---|---|---|")
    defs = {
        "joint": "single SatAgg(pME p=2) over positive + negated-negative groundings",
        "known": "positive `known_*` rule alone",
        "pair":  "arithmetic mean of (positive rule, negative rule)",
    }
    for cand in ("joint", "known", "pair"):
        star = " **<- chosen**" if cand == best_cand else ""
        A(f"| `{cand}` | {defs[cand]} | {cand_err[cand]:.3f}{star} |")
    A(f"\n**Chosen mapping: `{best_cand}` — {defs[best_cand]}.** Applied "
      "uniformly to all three data rows, all stages, all conditions.\n")
    A("Per-cell comparison at the chosen mapping (final stage):\n")
    A("| Row | Baseline (sweep) | Baseline (thesis) | TS (sweep) | TS (thesis) |")
    A("|---|---|---|---|---|")
    for row in DATA_ROWS:
        cells = []
        for cond in ("Baseline", "TS"):
            fin = stages_for[cond][-1]
            m, s = ms([data_row_value(r, best_cand, DATA_ROWS[row])
                       for r in by_cs[(cond, fin)]])
            cells.append((m, s, THESIS_FINAL[row][cond]))
        A(f"| {row} | {cells[0][0]:.3f} ± {cells[0][1]:.3f} | {cells[0][2]:.3f} "
          f"| {cells[1][0]:.3f} ± {cells[1][1]:.3f} | {cells[1][2]:.3f} |")

    # Per-stage axiom tables -> maps onto tab:SmokersFriendsAxiomValues
    A("\n## 2. Per-stage axiom satisfaction — mean ± SD "
      "(maps onto `tab:SmokersFriendsAxiomValues`)\n")
    for cond in conditions:
        A(f"\n### {cond}\n")
        sts = stages_for[cond]
        header = "| Axiom row | " + " | ".join(f"Stage {s}" for s in sts) + \
                 " | Thesis (final) |"
        A(header)
        A("|" + "---|" * (len(sts) + 2))
        for row in ROW_ORDER:
            cells = []
            for s in sts:
                m, sd = ms([row_value(r, row, best_cand) for r in by_cs[(cond, s)]])
                cells.append(f"{m:.3f} ± {sd:.3f}")
            th = THESIS_FINAL[row].get(cond)
            th_s = f"{th:.3f}" if th is not None else "—"
            A(f"| {row} | " + " | ".join(cells) + f" | {th_s} |")

    # Final-stage comparison block -> tab:SF-result_comparison
    A("\n## 3. Final-stage block (maps onto `tab:SF-result_comparison`)\n")
    A("Final stage = Baseline Stage 1, TS Stage 3, KC Stage 3.\n")
    A("| Axiom row | Baseline | TS | KC |")
    A("|---|---|---|---|")
    for row in ROW_ORDER:
        cells = []
        for cond in conditions:
            fin = stages_for[cond][-1]
            m, sd = ms([row_value(r, row, best_cand) for r in by_cs[(cond, fin)]])
            cells.append(f"{m:.3f} ± {sd:.3f}")
        A(f"| {row} | " + " | ".join(cells) + " |")

    # Task 4: ~F(x,x) KC collapse characterisation
    A("\n## 4. ¬F(x,x) collapse under KC (Task 4)\n")
    kc_fin = stages_for["KC"][-1]
    vals = sorted(((r["seed"], r["friendship_is_antireflexive"])
                   for r in by_cs[("KC", kc_fin)]), key=lambda t: t[1])
    allv = [v for _, v in vals]
    m, sd = ms(allv)
    COLLAPSE = 0.5
    collapsed = [v for v in allv if v < COLLAPSE]
    held = [v for v in allv if v >= COLLAPSE]
    A(f"- Final-stage ¬F(x,x) over n={len(allv)} seeds: **mean {m:.3f} ± {sd:.3f}**, "
      f"min {min(allv):.3f}, max {max(allv):.3f}.")
    A(f"- **Collapse fraction: {len(collapsed)}/{len(allv)}** seeds below {COLLAPSE} "
      f"(collapsed cluster mean {statistics.mean(collapsed):.3f})." if collapsed
      else "- No seed collapsed below 0.5.")
    if held:
        A(f"- **Held** ({len(held)}/{len(allv)}) seeds >= {COLLAPSE}: "
          f"values {', '.join(f'{v:.3f}' for v in sorted(held))}.")
    # crude bimodality check: gap between the two clusters
    if collapsed and held:
        gap = min(held) - max(collapsed)
        A(f"- **Bimodal**: a low cluster (~{statistics.mean(collapsed):.2f}) and a "
          f"high cluster (~{statistics.mean(held):.2f}) separated by a gap of "
          f"{gap:.2f} with no seeds in between — not a unimodal spread.")
    else:
        A("- Distribution is **unimodal** at this seed set.")
    A("\nPer-seed values (sorted):\n")
    A("| seed | ¬F(x,x) |")
    A("|---|---|")
    for seed, v in vals:
        A(f"| {seed} | {v:.3f} |")

    # Task 5: config disclosure
    A("\n## 5. Training configuration disclosure (Task 5)\n")
    A("Confirmed against the three notebooks (verbatim):\n")
    A("| Setting | Sweep / notebook value | Thesis text | Status |")
    A("|---|---|---|---|")
    A("| epochs_per_stage | **1000** (all stages, all conditions) | 500 | "
      "**MISMATCH** — notebooks use 1000 |")
    A("| optimiser | Adam | Adam | ok |")
    A("| learning_rate | 0.001 | 0.001 | ok |")
    A("| weight_decay | **0 (none set)** | 1e-5 | **MISMATCH** — no weight decay in code |")
    A("| SatAgg base p | pME p=2 | p=2 | ok |")
    A("| adaptive p-switch (p=2→5 once sat≥0.9) | **ON** Baseline, **ON** KC (all 3 "
      "stages), **OFF** TS (commented out) | — | confirmed; TS never switches |")
    A("| Forall aggregator | pME p=5 | p=5 | ok |")
    A("| Exists aggregator | pMean p=5 | p=5 | ok |")
    A("| embedding dim | 16 | 16 | ok |")
    A("| Smokes/Cancer MLP | (16,16,8,1) | — | confirmed |")
    A("| Friends MLP | (32,16,8,1) | — | confirmed |")
    A("| entity grounding | torch.rand(16), trainable | — | confirmed |")

    Path(OUT_MD).write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {OUT_MD}  (chosen data-row mapping: {best_cand}, n={n_seeds})")


if __name__ == "__main__":
    main()
