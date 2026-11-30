"""Measure how much middle-up's reported metrics shift when the same-shape/
same-colour decode is corrected from exact-match (==1/==2) to set membership
({1,3}/{2,3}). Same trained model evaluated both ways -> the shift is purely
the evaluation fix (Figure 4.8 = same_color/same_shape false-positive counts).

Usage: python middleup_decode_shift.py <epochs> <seed> [modes]
"""
import sys, os, json
import numpy as np
import torch
import ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, CLE)
os.chdir(CLE)  # relative datapath 'clevr_rcnn_pretrained'
import CLE4EVR_CR_trainer_middle_up as M

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
MODES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["baseline", "two_per_stage"]

OLD = {"shape": (1,), "color": (2,), "object": (3,)}     # buggy exact-match decode
NEW = {"shape": (1, 3), "color": (2, 3), "object": (3,)}  # corrected set-membership


def cfg(mode):
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4,
            "epochs_per_stage": EPOCHS, "batch_size": 128,
            "datapath": "clevr_rcnn_pretrained", "mode": mode,
            "wandb_logging": False, "wandb_project": "x",
            "recall_mode": "uniform", "early_stopping": False}


def counts(pred_pos, label, pos_set):
    gt = np.zeros_like(label, dtype=bool)
    for v in pos_set:
        gt |= (label == v)
    tp = int((pred_pos & gt).sum()); fp = int((pred_pos & ~gt).sum())
    tn = int((~pred_pos & ~gt).sum()); fn = int((~pred_pos & gt).sum())
    acc = (tp + tn) / len(label)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, acc=acc, prec=prec, rec=rec, f1=f1)


@torch.no_grad()
def evaluate(trainer):
    preds = {k: [] for k in ("shape", "color", "object")}
    labels = []
    models = {"shape": trainer.same_shape, "color": trainer.same_color, "object": trainer.same_object}
    for m in models.values():
        pass
    dl = torch.utils.data.DataLoader(trainer.dataset_test, batch_size=256, shuffle=False)
    for batch in dl:
        imgs = batch[0].to(trainer.device)
        labels.append(batch[1].numpy())
        for k, mdl in models.items():
            out = mdl(ltn.Variable("x", imgs)).value.detach().cpu().numpy().reshape(-1)
            preds[k].append(out > 0.5)
    label = np.concatenate(labels)
    for k in preds:
        preds[k] = np.concatenate(preds[k])
    return preds, label


def run_mode(mode):
    trainer = M.CLE4EVR_CR_trainer_middle_up(cfg(mode))
    trainer.train_all()
    preds, label = evaluate(trainer)
    out = {"mode": mode, "seed": SEED, "epochs": EPOCHS, "n_test": int(len(label))}
    for k in ("shape", "color", "object"):
        out[k] = {"old": counts(preds[k], label, OLD[k]), "new": counts(preds[k], label, NEW[k])}
    return out


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED} modes={MODES}")
    results = [run_mode(m) for m in MODES]
    outpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"decode_shift_e{EPOCHS}_s{SEED}.json")
    json.dump(results, open(outpath, "w"), indent=2)
    for r in results:
        print(f"\n===== mode={r['mode']} seed={r['seed']} =====")
        for k in ("shape", "color", "object"):
            o, n = r[k]["old"], r[k]["new"]
            print(f"  same_{k:<6}  OLD acc={o['acc']:.4f} F1={o['f1']:.4f} FP={o['fp']:>4}  ->  "
                  f"NEW acc={n['acc']:.4f} F1={n['f1']:.4f} FP={n['fp']:>4}   (dFP={n['fp']-o['fp']:+d})")
    print(f"\nSaved -> {outpath}")
