"""Quantify the dropout-at-eval effect flagged by the fairness audit.

Trains one seed of both arms (relational bottom_up_clean, two_per_stage middle_up)
and scores each trained model TWICE with the same unified metric:
  train-mode (dropout active)   -- what bench_e100.json reported
  eval-mode  (deterministic)    -- what should be published

Usage: python bench_evalmode.py <epochs> <seed>
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, CLE); os.chdir(CLE)
import CLE4EVR_CR_trainer_bottom_up_clean as B
import CLE4EVR_CR_trainer_middle_up as MU

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
POS = {"shape": (1, 3), "color": (2, 3), "object": (3,)}


def get_modules(trainer):
    return [trainer.same_shape.model, trainer.same_color.model, trainer.same_object.model]


@torch.no_grad()
def eval_relational(trainer, deterministic):
    mods = get_modules(trainer)
    for m in mods:
        m.eval() if deterministic else m.train()
    models = {"shape": trainer.same_shape, "color": trainer.same_color, "object": trainer.same_object}
    preds = {k: [] for k in models}; labels = []
    dl = torch.utils.data.DataLoader(trainer.dataset_test, batch_size=256, shuffle=False)
    for batch in dl:
        imgs = batch[0].to(trainer.device); labels.append(batch[1].numpy())
        for k, m in models.items():
            preds[k].append(m(ltn.Variable("x", imgs)).value.detach().cpu().numpy().reshape(-1) > 0.5)
    label = np.concatenate(labels); res = {}
    for k in models:
        p = np.concatenate(preds[k]); gt = np.zeros_like(label, bool)
        for v in POS[k]:
            gt |= (label == v)
        tp = int((p & gt).sum()); fp = int((p & ~gt).sum())
        tn = int((~p & ~gt).sum()); fn = int((~p & gt).sum())
        acc = (tp + tn) / len(label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        res[k] = {"acc": acc, "f1": (2 * prec * rec / (prec + rec)) if prec + rec else 0.0}
    return res


def bottom_cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "replay_mode": "relational", "hidden_channels": 64, "dropout": 0.5}


def middle_cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "two_per_stage",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform", "early_stopping": False}


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED}")
    out = {"epochs": EPOCHS, "seed": SEED}
    for name, cls, cfg in (("bottom_relational", B.CLE4EVR_CR_trainer_bottom_up_clean, bottom_cfg),
                            ("middle_two_per_stage", MU.CLE4EVR_CR_trainer_middle_up, middle_cfg)):
        t = cls(cfg()); t.train_all()
        out[name] = {"train_mode": eval_relational(t, deterministic=False),
                     "eval_mode": eval_relational(t, deterministic=True)}
        for mode in ("train_mode", "eval_mode"):
            r = out[name][mode]
            print(f"  [{name}][{mode}] object acc={r['object']['acc']:.4f} F1={r['object']['f1']:.4f} "
                  f"shape acc={r['shape']['acc']:.4f} color acc={r['color']['acc']:.4f}", flush=True)
    path = os.path.join(RESULTS, f"evalmode_e{EPOCHS}_s{SEED}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"Saved -> {path}")
