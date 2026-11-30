"""Falsification test: is same_object's 0.90 earned ONLY via the composition axioms?

Two arms, both with the new relational replay, identical otherwise:
  with_comp : normal curriculum (stage 5 trains rules 25-26)        -> expect ~0.90
  no_comp   : stage 5 runs with new_rules=[] (rules 25-26 NEVER used;
              old relational rules still rehearsed)                  -> same_object must
              stay ~untrained (chance/base-rate, F1 garbage). If it performs well
              WITHOUT its axioms, something is leaking into the predicate or eval.

Also logs an agreement probe: how often does thresholded same_object match
thresholded (same_shape AND same_color) on the test set? High agreement in
with_comp = behaviour is genuinely compositional.

Usage: python cheat_ablation.py <epochs> <seed>
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, CLE); os.chdir(CLE)
import CLE4EVR_CR_trainer_bottom_up_clean as B

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
POS = {"shape": (1, 3), "color": (2, 3), "object": (3,)}

COLOR = list(range(1, 11)); SHAPE = list(range(11, 21))


def cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "replay_mode": "relational", "hidden_channels": 64, "dropout": 0.5}


@torch.no_grad()
def eval_all(trainer):
    models = {"shape": trainer.same_shape, "color": trainer.same_color, "object": trainer.same_object}
    preds = {k: [] for k in models}; labels = []
    dl = torch.utils.data.DataLoader(trainer.dataset_test, batch_size=256, shuffle=False)
    for batch in dl:
        imgs = batch[0].to(trainer.device); labels.append(batch[1].numpy())
        for k, m in models.items():
            preds[k].append(m(ltn.Variable("x", imgs)).value.detach().cpu().numpy().reshape(-1) > 0.5)
    label = np.concatenate(labels)
    p = {k: np.concatenate(v) for k, v in preds.items()}
    out = {}
    for k in models:
        gt = np.zeros_like(label, bool)
        for v in POS[k]:
            gt |= (label == v)
        tp = int((p[k] & gt).sum()); fp = int((p[k] & ~gt).sum())
        tn = int((~p[k] & ~gt).sum()); fn = int((~p[k] & gt).sum())
        acc = (tp + tn) / len(label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[k] = {"acc": acc, "f1": (2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
                  "fires_pos": float(p[k].mean())}
    # compositional agreement: object_pred vs (shape_pred AND color_pred)
    comp = p["shape"] & p["color"]
    out["object_vs_composed_agreement"] = float((p["object"] == comp).mean())
    return out


def run(with_comp):
    trainer = B.CLE4EVR_CR_trainer_bottom_up_clean(cfg())
    learned = []
    stages = [("colors", COLOR), ("shapes", SHAPE), ("rel_color", [21, 22]), ("rel_shape", [23, 24])]
    for name, rules in stages:
        trainer.train_stage(new_rules=rules, old_rules=(learned.copy() or None), stage_name=name)
        learned.extend(rules)
    # Stage 5: composition -- the arm difference
    comp_rules = [25, 26] if with_comp else []
    trainer.train_stage(new_rules=comp_rules, old_rules=learned.copy(), stage_name="composition")
    return eval_all(trainer)


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED}")
    results = {}
    for arm, wc in (("with_comp", True), ("no_comp", False)):
        results[arm] = run(wc)
        r = results[arm]
        print(f"\n===== {arm} =====")
        for k in ("shape", "color", "object"):
            print(f"  same_{k:<6} acc={r[k]['acc']:.4f} F1={r[k]['f1']:.4f} fires_pos={r[k]['fires_pos']:.3f}")
        print(f"  object vs (shape AND color) agreement: {r['object_vs_composed_agreement']:.4f}")
    out = os.path.join(RESULTS, f"cheat_ablation_e{EPOCHS}_s{SEED}.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")
