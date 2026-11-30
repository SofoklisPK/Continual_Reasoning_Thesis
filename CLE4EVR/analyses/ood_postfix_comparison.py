"""Post-fix OOD comparison: relational-replay bottom_up_clean vs middle_up two_per_stage.

Protocol mirrors the middle-up OOD evaluation (ood_evaluation_notebook): N independent
seeds, evaluate each trained model on the in-distribution test split (2238) AND the
OOD split (576; all 80 per-object (shape,colour) combos NOVEL vs train's 20), using
thresholded (0.5) relational predictions vs label-derived ground truth
(same_color={2,3}, same_shape={1,3}, same_object={3}), mean +/- std + generalization gap.

Scoring uses deterministic .eval() mode (audit finding: prior benchmark left dropout on).

Usage: python ood_postfix_comparison.py <epochs> <seeds csv>
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, CLE); os.chdir(CLE)
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
import CLE4EVR_CR_trainer_middle_up as MU

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [42, 123, 7, 1000, 2024]
POS = {"shape": (1, 3), "color": (2, 3), "object": (3,)}
OOD_PATH = "clevr_ood_test_rcnn_pretrained"


@torch.no_grad()
def eval_split(trainer, dataset):
    for m in (trainer.same_shape.model, trainer.same_color.model, trainer.same_object.model):
        m.eval()
    models = {"shape": trainer.same_shape, "color": trainer.same_color, "object": trainer.same_object}
    preds = {k: [] for k in models}; labels = []
    dl = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)
    for batch in dl:
        imgs = batch[0].to(trainer.device); labels.append(np.asarray(batch[1]))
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
    res["overall_acc"] = float(np.mean([res[k]["acc"] for k in models]))
    return res


def bottom_cfg(seed):
    return {"image_size": 28, "seed": seed, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "replay_mode": "relational", "hidden_channels": 64, "dropout": 0.5}


def middle_cfg(seed):
    return {"image_size": 28, "seed": seed, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "two_per_stage",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform", "early_stopping": False}


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seeds={SEEDS}", flush=True)
    ood_ds = clevr_dataset.OOD_CLEVR(base_path=OOD_PATH)
    print(f"OOD samples: {len(ood_ds)}", flush=True)
    out = {"epochs": EPOCHS, "seeds": SEEDS, "bottom_relational": [], "middle_two_per_stage": []}
    for seed in SEEDS:
        for name, cls, cfg in (("bottom_relational", B.CLE4EVR_CR_trainer_bottom_up_clean, bottom_cfg),
                                ("middle_two_per_stage", MU.CLE4EVR_CR_trainer_middle_up, middle_cfg)):
            t = cls(cfg(seed)); t.train_all()
            r = {"seed": seed,
                 "test": eval_split(t, t.dataset_test),
                 "ood": eval_split(t, ood_ds)}
            out[name].append(r)
            print(f"[seed {seed}][{name}] TEST obj={r['test']['object']['acc']:.3f} "
                  f"OOD obj={r['ood']['object']['acc']:.3f} OOD overall={r['ood']['overall_acc']:.3f}", flush=True)
        # checkpoint partial results each seed
        path = os.path.join(RESULTS, f"ood_postfix_e{EPOCHS}.json")
        json.dump(out, open(path, "w"), indent=2)

    # summary
    def ms(rows, split, pred, key):
        v = [r[split][pred][key] for r in rows]
        return np.mean(v), np.std(v)
    print("\n================= SUMMARY (mean+/-std over seeds) =================")
    for name in ("bottom_relational", "middle_two_per_stage"):
        rows = out[name]
        print(f"\n--- {name} ---")
        for split in ("test", "ood"):
            parts = []
            for pred in ("object", "shape", "color"):
                m, s = ms(rows, split, pred, "acc"); f, _ = ms(rows, split, pred, "f1")
                parts.append(f"{pred} acc={m:.3f}+/-{s:.3f} F1={f:.3f}")
            print(f"  {split.upper():<5} " + " | ".join(parts))
        gap_o = ms(rows, "test", "object", "acc")[0] - ms(rows, "ood", "object", "acc")[0]
        print(f"  generalization gap (object acc): {gap_o:+.4f}")
    print(f"\nSaved -> {path}")
