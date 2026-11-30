"""G5 (paper gate, papers/paper4_outline.md): compute-matched control for the
bottom-up vs middle-up parity claim, plus a rehearsal-intensity control.

The July parity result (bottom-up with dependency-targeted replay 0.912 vs
middle-up two_per_stage 0.917, same-object test acc) compared arms at equal
epochs-per-stage, giving the 5-stage bottom-up ~67% more gradient steps
(500 vs 300 stage-epochs). Also, dependency-targeted replay rehearses the
relational axioms every batch — a heavier schedule than middle-up's sampled
recall. Three arms close both caveats:

  A. bottom-up, relational replay, 60 epochs/stage (5x60 = 300 stage-epochs,
     matching middle-up's 3x100): does parity survive the matched budget?
  B. middle-up, two_per_stage, 167 epochs/stage (3x167 = 501, matching the
     bottom-up e100 budget): does middle-up gain from the extra compute?
  C. middle-up, two_per_stage, FULL replay (all prior rules every batch, no
     sampling), 100 epochs/stage: does rehearsal intensity change anything in
     the non-collapsing setting? Also the "dependency-targeted rehearsal is
     at worst neutral" check, since full replay is dependency-complete.

Reference points (existing artifacts): bottom-up relational e100 object head
test 0.916+/-0.004 (5 seeds, ood_postfix_e100.json), middle-up two_per_stage
e100 0.916+/-0.002; deterministic-eval bests 0.912 / 0.917.

Usage: python g5_compute_matched.py <seed>   (one seed per invocation; chain seeds)
Output: g5_compute_matched_s{seed}.json
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); sys.path.insert(0, HERE); os.chdir(CLE)
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
import CLE4EVR_CR_trainer_middle_up as MU
from ood_diagnostic import probe

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42


class MiddleUpFullReplay(MU.CLE4EVR_CR_trainer_middle_up):
    """Identical to the middle-up trainer except rehearsal includes ALL prior
    rules every batch (no down-sampling to len(new_rules))."""

    def calculate_rules(self, batch_data, new_rules_list=[1, 2, 3, 4, 5, 6],
                        old_rules_list=None):
        self.populate_variables(batch_data)
        rules = []
        rule_mapping = {
            1: (self.var_same_color, lambda x: self.same_color(x)),
            2: (self.var_not_same_color, lambda x: self.Not(self.same_color(x))),
            3: (self.var_same_shape, lambda x: self.same_shape(x)),
            4: (self.var_not_same_shape, lambda x: self.Not(self.same_shape(x))),
            5: (self.var_obj_pair,
                lambda x: self.Implies(self.And(self.same_shape(x), self.same_color(x)),
                                       self.same_object(x))),
            6: (self.var_obj_pair,
                lambda x: self.Implies(self.Or(self.Not(self.same_shape(x)),
                                               self.Not(self.same_color(x))),
                                       self.Not(self.same_object(x)))),
        }
        def add_rules(rule_numbers):
            for rn in rule_numbers:
                var, condition = rule_mapping[rn]
                rules.append(self.Forall(var, condition(var)))
        if old_rules_list is not None:
            add_rules(old_rules_list)  # full replay: every prior rule, every batch
        add_rules(new_rules_list)
        sat_level = self.SatAgg(*rules)
        return sat_level, rules


def bottom_cfg(epochs):
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": epochs,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "replay_mode": "relational", "hidden_channels": 64, "dropout": 0.5}


def middle_cfg(epochs):
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": epochs,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "two_per_stage",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "early_stopping": False}


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} seed={SEED}", flush=True)
    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"seed": SEED}

    ta = B.CLE4EVR_CR_trainer_bottom_up_clean(bottom_cfg(60)); ta.train_all()
    results["A_bottom_relational_e60"] = {"test": probe(ta, ta.dataset_test, True),
                                          "ood": probe(ta, ood, True)}
    print("A done:", json.dumps(results["A_bottom_relational_e60"]["test"]["object_head"]), flush=True)

    tb = MU.CLE4EVR_CR_trainer_middle_up(middle_cfg(167)); tb.train_all()
    results["B_middle_two_e167"] = {"test": probe(tb, tb.dataset_test, False),
                                    "ood": probe(tb, ood, False)}
    print("B done:", json.dumps(results["B_middle_two_e167"]["test"]["object_head"]), flush=True)

    tc = MiddleUpFullReplay(middle_cfg(100)); tc.train_all()
    results["C_middle_fullreplay_e100"] = {"test": probe(tc, tc.dataset_test, False),
                                           "ood": probe(tc, ood, False)}
    print("C done:", json.dumps(results["C_middle_fullreplay_e100"]["test"]["object_head"]), flush=True)

    path = os.path.join(OUT, f"g5_compute_matched_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=2)
    print(f"Saved -> {path}", flush=True)
