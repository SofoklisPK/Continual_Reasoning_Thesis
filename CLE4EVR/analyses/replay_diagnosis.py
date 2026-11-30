"""Revised-replay test + per-stage trace of bottom_up_clean's same_shape collapse.

Architecture is identical to middle_up (which learns same_shape at ~0.92), so the
collapse is a curriculum/replay artifact. bottom_up_clean's replay SAMPLES only
len(new_rules) old rules per batch (np.random.choice), so during later stages the
20 concept rules drown out the 4 relational rules (21-24) that same_shape/same_color
need to stay grounded, and the per-stage Adam reset restarts momentum every stage.

We trace same_shape/same_color/same_object AFTER EACH STAGE, under replay variants:
  sampled       : control (len(new) sampled, Adam reset per stage)  -- current code
  full          : recall ALL old rules every batch (Adam reset)
  full_noreset  : full recall + one optimizer across the whole curriculum
  relational    : ALWAYS recall relational/composition rules 21-26 present in old,
                  plus a small sample of concept rules (structured replay)

Usage: python replay_diagnosis.py <epochs> <seed> <variants csv>
"""
import sys, os, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, CLE); os.chdir(CLE)
import CLE4EVR_CR_trainer_bottom_up_clean as M

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
VARIANTS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["sampled", "full", "full_noreset", "relational"]

COLOR = list(range(1, 11)); SHAPE = list(range(11, 21))
REL_C = [21, 22]; REL_S = [23, 24]; COMP = [25, 26]
STAGES = [("colors", COLOR), ("shapes", SHAPE), ("rel_color", REL_C), ("rel_shape", REL_S), ("composition", COMP)]


class ReplayVariant(M.CLE4EVR_CR_trainer_bottom_up_clean):
    def __init__(self, config, replay_mode, reset_opt):
        self.replay_mode = replay_mode
        self.reset_opt = reset_opt
        self._opt = None
        super().__init__(config)

    def _select_recall(self, old_rules, new_rules):
        old = list(old_rules)
        if self.replay_mode == "full":
            return old
        if self.replay_mode == "relational":
            rel = [r for r in old if r >= 21]              # always keep relational+composition
            others = [r for r in old if r < 21]
            k = min(len(new_rules), len(others))
            if k > 0:
                w = self._get_recall_weights(others)
                others = list(np.random.choice(others, size=k, replace=False, p=w))
            else:
                others = []
            return rel + others
        # sampled (control)
        if len(old) > len(new_rules):
            w = self._get_recall_weights(old)
            return list(np.random.choice(old, size=len(new_rules), replace=False, p=w))
        return old

    def calculate_rules(self, batch_data, new_rules, old_rules=None):
        variables = self._populate_variables(batch_data)
        rm = self._build_rule_mapping(variables)
        rules = []
        if old_rules:
            for idx in self._select_recall(old_rules, new_rules):
                if idx in rm:
                    var, cond = rm[idx]; rules.append(self.Forall(var, cond(var)))
        for idx in new_rules:
            if idx in rm:
                var, cond = rm[idx]; rules.append(self.Forall(var, cond(var)))
        if not rules:
            return torch.tensor(0.5, device=self.device), []
        return self.SatAgg(*rules), rules

    def train_stage(self, new_rules, old_rules=None, stage_name=""):
        if self.reset_opt or self._opt is None:
            self._opt = torch.optim.Adam(self.get_parameters(), lr=self.lr)
        opt = self._opt
        for _ in range(self.epochs):
            for batch_data in self.dataloader_train:
                opt.zero_grad()
                sat, _ = self.calculate_rules(batch_data, new_rules=new_rules, old_rules=old_rules)
                (1 - sat).backward()
                opt.step()
        return 0.0, 0.0


def cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "hidden_channels": 64, "dropout": 0.5}


def run(variant):
    reset = variant != "full_noreset"
    replay = {"sampled": "sampled", "full": "full", "full_noreset": "full", "relational": "relational"}[variant]
    t = ReplayVariant(cfg(), replay_mode=replay, reset_opt=reset)
    learned, trace = [], []
    for name, rules in STAGES:
        t.train_stage(new_rules=rules, old_rules=(learned.copy() or None), stage_name=name)
        learned.extend(rules)
        m = t.test_predicates()
        trace.append({"after": name, "shape": m["same_shape_acc"], "color": m["same_color_acc"],
                      "object": m["same_object_acc"], "obj_pos": m["mean_same_object_pos"]})
    return {"variant": variant, "seed": SEED, "epochs": EPOCHS, "trace": trace}


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED} variants={VARIANTS}")
    results = [run(v) for v in VARIANTS]
    out = os.path.join(RESULTS, f"replay_e{EPOCHS}_s{SEED}.json")
    json.dump(results, open(out, "w"), indent=2)
    for r in results:
        print(f"\n===== {r['variant']} (seed {r['seed']}) =====")
        print(f"  {'after stage':<14}{'shape':>8}{'color':>8}{'object':>8}{'obj_pos':>9}")
        for s in r["trace"]:
            print(f"  {s['after']:<14}{s['shape']:>8.3f}{s['color']:>8.3f}{s['object']:>8.3f}{s['obj_pos']:>9.3f}")
    print(f"\nSaved -> {out}")
