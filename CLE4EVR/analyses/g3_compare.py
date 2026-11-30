"""Aggregate the G3 comparison: staged CR (ood_diagnostic_e100_s*.json) vs
joint training (g3_joint_ood_e100_s*.json), per probe, mean +/- sd over seeds.

Usage: python g3_compare.py   (from anywhere)
Writes g3_comparison_summary.json and prints the side-by-side table.
"""
import json
import statistics
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"
SEEDS = (42, 123, 7)

PROBES = [
    ("y_acc_4class_relational", None),
    ("object_head", "acc"),
    ("object_composed_relational", "acc"),
    ("shape_head", "acc"),
    ("color_head", "acc"),
    ("concept_colour_acc", None),
    ("concept_shape_acc", None),
    ("shape_from_concepts", "acc"),
    ("color_from_concepts", "acc"),
    ("object_from_concepts", "acc"),
    ("y_acc_4class_concepts", None),
]


def get(d, key, sub):
    v = d.get(key)
    if v is None:
        return None
    return v[sub] if sub else v


def collect(pattern, arm_key):
    per_probe = {}
    for seed in SEEDS:
        f = OUT / pattern.format(seed=seed)
        if not f.exists():
            print(f"missing: {f.name}")
            continue
        data = json.loads(f.read_text())[arm_key]
        for split in ("test", "ood"):
            for key, sub in PROBES:
                v = get(data[split], key, sub)
                if v is not None:
                    per_probe.setdefault((split, key), []).append(v)
    return {k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0, len(v))
            for k, v in per_probe.items()}


arms = {
    "staged_bottom (relational replay, c_sup=1)": collect("ood_diagnostic_e100_s{seed}.json", "bottom"),
    "joint_bottom (baseline, c_sup=1)": collect("g3_joint_ood_e100_s{seed}.json", "bottom_joint"),
    "staged_middle (two_per_stage, c_sup=0)": collect("ood_diagnostic_e100_s{seed}.json", "middle"),
    "joint_middle (baseline, c_sup=0)": collect("g3_joint_ood_e100_s{seed}.json", "middle_joint"),
}

summary = {}
print(f"{'probe':<34} " + " | ".join(f"{n.split(' ')[0]:>22}" for n in arms))
for split in ("test", "ood"):
    print(f"--- {split.upper()} ---")
    for key, sub in PROBES:
        row = []
        for name, res in arms.items():
            v = res.get((split, key))
            row.append(f"{v[0]:.3f}+/-{v[1]:.3f} (n={v[2]})" if v else "--")
            summary.setdefault(name, {}).setdefault(split, {})[key] = (
                {"mean": v[0], "sd": v[1], "n": v[2]} if v else None)
        label = key + (f".{sub}" if sub else "")
        print(f"{label:<34} " + " | ".join(f"{c:>22}" for c in row))

(OUT / "g3_comparison_summary.json").write_text(json.dumps(summary, indent=2))
print("\nSaved -> g3_comparison_summary.json")
