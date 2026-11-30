"""Marconato-protocol OOD number from saved weights (no retraining).

COOL's OOD set (Marconato et al. 2023, Table 7 / App. C.3) is 300 images that are
ALL label 0 (objects differ in both attributes). The repo's OOD set (576) has all
four labels. For a fair comparison, compute per-class OOD label accuracy and report
the class-0-conditional accuracy = what our models would score on THEIR protocol.

Loads the 6 saved checkpoints (both arms x 3 seeds), builds the 4-class prediction
from thresholded relational same_shape/same_color (as in ood_diagnostic), reports
per-class accuracy + overall + class-0 conditional.
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
RES = RESULTS
sys.path.insert(0, CLE); os.chdir(CLE)
import clevr_dataset
from CLE4EVR_CR_trainer_bottom_up_clean import RelationalCNN
from CLE4EVR_CR_trainer_middle_up import Simple_CNN

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 7]

ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
dl = torch.utils.data.DataLoader(ood, batch_size=256, shuffle=False)


def load_nets(arm, seed):
    ckpt = torch.load(os.path.join(RES, f"{arm}_e100_s{seed}.pt"), map_location=DEV)
    if arm == "bottom_relational":
        mk = lambda: RelationalCNN(hidden_channels=64, dropout=0.5).to(DEV)
    else:
        mk = lambda: Simple_CNN(hidden_channels=64, output_dim=1, dropout=0.5,
                                img_channels=3, img_concept_size=56).to(DEV)
    nets = {}
    for k in ("same_shape", "same_color"):
        n = mk(); n.load_state_dict(ckpt[k]); n.eval(); nets[k] = n
    return nets


@torch.no_grad()
def y_pred_labels(nets):
    preds_s, preds_c, labels = [], [], []
    for batch in dl:
        imgs = batch[0].to(DEV)
        labels.append(np.asarray(batch[1]))
        out_s = nets["same_shape"](imgs).detach().cpu().numpy().reshape(-1) > 0.5
        out_c = nets["same_color"](imgs).detach().cpu().numpy().reshape(-1) > 0.5
        preds_s.append(out_s); preds_c.append(out_c)
    s = np.concatenate(preds_s); c = np.concatenate(preds_c); y = np.concatenate(labels)
    yp = np.zeros_like(y)
    yp[s & ~c] = 1; yp[~s & c] = 2; yp[s & c] = 3
    return yp, y


results = {}
for arm in ("bottom_relational", "middle_two_per_stage"):
    per_seed = []
    for seed in SEEDS:
        yp, y = y_pred_labels(load_nets(arm, seed))
        row = {"seed": seed, "overall": float((yp == y).mean())}
        for cls in range(4):
            m = y == cls
            row[f"class{cls}_acc"] = float((yp[m] == cls).mean())
            row[f"class{cls}_n"] = int(m.sum())
        per_seed.append(row)
    results[arm] = per_seed
    print(f"\n===== {arm} =====")
    print(f"  {'seed':>6}{'overall':>9}{'cls0(=Marconato OOD)':>22}{'cls1':>7}{'cls2':>7}{'cls3':>7}")
    for r in per_seed:
        print(f"  {r['seed']:>6}{r['overall']:>9.3f}{r['class0_acc']:>22.3f}"
              f"{r['class1_acc']:>7.3f}{r['class2_acc']:>7.3f}{r['class3_acc']:>7.3f}")
    for key in ("overall", "class0_acc", "class1_acc", "class2_acc", "class3_acc"):
        v = [r[key] for r in per_seed]
        print(f"  mean {key:<12} {np.mean(v):.3f} +/- {np.std(v):.3f}")

out = os.path.join(RES, "marconato_protocol_probe.json")
json.dump(results, open(out, "w"), indent=2)
print(f"\nSaved -> {out}")
