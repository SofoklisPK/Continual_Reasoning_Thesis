"""OOD diagnostic probes (EVAL-ONLY): where does compositional generalization break?

Trains one model per arm (relational bottom_up_clean, two_per_stage middle_up),
then on TEST and OOD computes:
  1. 4-class y-accuracy from (shape,color) relational thresholds  [Marconato-comparable]
  2. object HEAD accuracy/F1 (the free neural predicate)
  3. object COMPOSED-AT-INFERENCE accuracy/F1: shape_pred AND color_pred
  4. bottom-up only: per-object concept-head accuracy (novel combos!) and
     concept-composed same_shape/same_color/same_object accuracy
Saves model state_dicts for future probes.

Usage: python ood_diagnostic.py <epochs> <seed>
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); os.chdir(CLE)
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
import CLE4EVR_CR_trainer_middle_up as MU

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
POS = {"shape": (1, 3), "color": (2, 3), "object": (3,)}


def binary_metrics(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum())
    tn = int((~pred & ~gt).sum()); fn = int((~pred & gt).sum())
    acc = (tp + tn) / len(gt)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"acc": acc, "f1": (2 * prec * rec / (prec + rec)) if prec + rec else 0.0}


@torch.no_grad()
def probe(trainer, dataset, has_concepts):
    for m in (trainer.same_shape.model, trainer.same_color.model, trainer.same_object.model):
        m.eval()
    cn = getattr(trainer, "color_net", None); sn = getattr(trainer, "shape_net", None)
    if cn is not None: cn.eval()
    if sn is not None: sn.eval()

    P = {"shape": [], "color": [], "object": []}
    labels = []
    conc = {"col_ok": 0, "shp_ok": 0, "n": 0,
            "cc_shape": [], "cc_color": []}  # concept-composed binary preds
    dl = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)
    for batch in dl:
        imgs = batch[0].to(trainer.device)
        labels.append(np.asarray(batch[1]))
        for k, mdl in (("shape", trainer.same_shape), ("color", trainer.same_color), ("object", trainer.same_object)):
            P[k].append(mdl(ltn.Variable("x", imgs)).value.detach().cpu().numpy().reshape(-1) > 0.5)
        if has_concepts and cn is not None:
            concepts = batch[2].to(trainer.device)  # [B,4]=[shape_L,colour_L,shape_R,colour_R]
            left, right = imgs[:, :, :, :28], imgs[:, :, :, 28:]
            cl, cr = cn(left).argmax(-1), cn(right).argmax(-1)
            sl, sr = sn(left).argmax(-1), sn(right).argmax(-1)
            conc["col_ok"] += int((cl == concepts[:, 1]).sum() + (cr == concepts[:, 3]).sum())
            conc["shp_ok"] += int((sl == concepts[:, 0]).sum() + (sr == concepts[:, 2]).sum())
            conc["n"] += 2 * imgs.shape[0]
            conc["cc_shape"].append((sl == sr).cpu().numpy())
            conc["cc_color"].append((cl == cr).cpu().numpy())

    label = np.concatenate(labels)
    p = {k: np.concatenate(v) for k, v in P.items()}
    gt = {}
    for k in POS:
        g = np.zeros_like(label, bool)
        for v in POS[k]:
            g |= (label == v)
        gt[k] = g

    out = {}
    # 1) 4-class y-accuracy from relational (shape,color) thresholds
    y_pred = np.zeros_like(label)
    y_pred[p["shape"] & ~p["color"]] = 1
    y_pred[~p["shape"] & p["color"]] = 2
    y_pred[p["shape"] & p["color"]] = 3
    out["y_acc_4class_relational"] = float((y_pred == label).mean())
    # 2) object HEAD
    out["object_head"] = binary_metrics(p["object"], gt["object"])
    # 3) object COMPOSED at inference from relational nets
    composed = p["shape"] & p["color"]
    out["object_composed_relational"] = binary_metrics(composed, gt["object"])
    out["shape_head"] = binary_metrics(p["shape"], gt["shape"])
    out["color_head"] = binary_metrics(p["color"], gt["color"])
    # 4) concept-level probes (bottom-up only)
    if has_concepts and cn is not None and conc["n"] > 0:
        out["concept_colour_acc"] = conc["col_ok"] / conc["n"]
        out["concept_shape_acc"] = conc["shp_ok"] / conc["n"]
        cc_s = np.concatenate(conc["cc_shape"]); cc_c = np.concatenate(conc["cc_color"])
        out["shape_from_concepts"] = binary_metrics(cc_s, gt["shape"])
        out["color_from_concepts"] = binary_metrics(cc_c, gt["color"])
        out["object_from_concepts"] = binary_metrics(cc_s & cc_c, gt["object"])
        y_c = np.zeros_like(label)
        y_c[cc_s & ~cc_c] = 1; y_c[~cc_s & cc_c] = 2; y_c[cc_s & cc_c] = 3
        out["y_acc_4class_concepts"] = float((y_c == label).mean())
    return out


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
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED}", flush=True)
    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"epochs": EPOCHS, "seed": SEED}

    # bottom-up (has concept heads)
    tb = B.CLE4EVR_CR_trainer_bottom_up_clean(bottom_cfg()); tb.train_all()
    torch.save({"color_net": tb.color_net.state_dict(), "shape_net": tb.shape_net.state_dict(),
                "same_color": tb.same_color_net.state_dict(), "same_shape": tb.same_shape_net.state_dict(),
                "same_object": tb.same_object_net.state_dict()},
               os.path.join(OUT, f"bottom_relational_e{EPOCHS}_s{SEED}.pt"))
    results["bottom"] = {"test": probe(tb, tb.dataset_test, True), "ood": probe(tb, ood, True)}
    print(json.dumps(results["bottom"], indent=1), flush=True)

    # middle-up (relational only)
    tm = MU.CLE4EVR_CR_trainer_middle_up(middle_cfg()); tm.train_all()
    torch.save({"same_color": tm.same_color.model.state_dict(), "same_shape": tm.same_shape.model.state_dict(),
                "same_object": tm.same_object.model.state_dict()},
               os.path.join(OUT, f"middle_two_per_stage_e{EPOCHS}_s{SEED}.pt"))
    results["middle"] = {"test": probe(tm, tm.dataset_test, False), "ood": probe(tm, ood, False)}
    print(json.dumps(results["middle"], indent=1), flush=True)

    path = os.path.join(OUT, f"ood_diagnostic_e{EPOCHS}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=2)
    print(f"Saved -> {path}", flush=True)
