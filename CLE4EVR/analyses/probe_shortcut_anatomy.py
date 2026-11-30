"""Per-combination anatomy of the shape-head confound shortcut on OOD (EVAL-ONLY).

Resolves the shortcut down to each of the 80 novel (shape, colour) combinations,
pooled across the 3 saved bottom-up seeds (42, 123, 7; relational replay, e100):
  1. per COLOUR-BLOCK proxy rate: do predictions land in the colour's training
     block? (graded: strongest for yellow/cyan, weakest for red/gray)
  2. per TRUE-SHAPE recognition: which shapes retain any genuine recognition
     (pyramid 0.34, triangular_prism 0.23, star_prism 0.19; the rest ~0)
  3. all 80 combos: modal prediction + frequency (15 combos are 100%
     deterministic, e.g. every purple tetrahedron -> "cone")
  4. named examples for the thesis (green cube -> tetrahedron 98%, etc.)

Also verifies the OOD meta column convention against the independent target
label (mapping shape=cols(0,2) decodes the 4-class target at 1.000; the swapped
mapping at 0.498), ruling out a column-order artifact in the OOD split.

Usage: python probe_shortcut_anatomy.py          (no args; reads saved *.pt)
Output: probe_shortcut_anatomy.json
"""
import sys, os, json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
RES = RESULTS
sys.path.insert(0, CLE); os.chdir(CLE)
import clevr_dataset
from CLE4EVR_CR_trainer_bottom_up_clean import ConceptCNN, CLE4EVR_CR_trainer_bottom_up_clean as T

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 7]
COL, SHP = T.COLORS, T.SHAPES
blk = lambda a: a // 2

ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")

# ---- 0. column-convention check on the OOD metas (independent ground truth) ----
c_arr = np.array([np.asarray(m["concepts"]) for m in ood.metas]).astype(int)
y_arr = np.array([int(m["target"]) for m in ood.metas])

def decode(shape_cols, colour_cols):
    ss = (c_arr[:, shape_cols[0]] == c_arr[:, shape_cols[1]]).astype(int)
    sc = (c_arr[:, colour_cols[0]] == c_arr[:, colour_cols[1]]).astype(int)
    return ss * 1 + sc * 2

column_check = {
    "mapping_shape_cols_0_2": float((decode((0, 2), (1, 3)) == y_arr).mean()),
    "mapping_swapped": float((decode((1, 3), (0, 2)) == y_arr).mean()),
}

# ---- run the shape head over OOD, all seeds, pooled ----
dl = torch.utils.data.DataLoader(ood, batch_size=256, shuffle=False)
TS, TC, PS = [], [], []
for seed in SEEDS:
    ckpt = torch.load(os.path.join(RES, f"bottom_relational_e100_s{seed}.pt"), map_location=DEV)
    shape_net = ConceptCNN(concepts=SHP, hidden_channels=64, dropout=0.5).to(DEV)
    shape_net.load_state_dict(ckpt["shape_net"]); shape_net.eval()
    with torch.no_grad():
        for batch in dl:
            imgs = batch[0].to(DEV); cc = batch[2]
            for crop, s_col, c_col in ((imgs[:, :, :, :28], 0, 1), (imgs[:, :, :, 28:], 2, 3)):
                TS.append(cc[:, s_col].numpy()); TC.append(cc[:, c_col].numpy())
                PS.append(shape_net(crop).argmax(-1).cpu().numpy())
TS, TC, PS = map(np.concatenate, (TS, TC, PS))

out = {"seeds": SEEDS, "n_pooled": int(len(TS)), "column_check": column_check,
       "training_blocks": {f"block_{b}": {"colours": [COL[2*b], COL[2*b+1]],
                                          "shapes": [SHP[2*b], SHP[2*b+1]]} for b in range(5)}}

# ---- 1. per colour-block ----
per_block = {}
for b in range(5):
    m = blk(TC) == b
    per_block[f"{COL[2*b]}/{COL[2*b+1]}"] = {
        "n": int(m.sum()),
        "pred_in_colour_block_proxy": float((blk(PS[m]) == b).mean()),
        "pred_in_true_shape_block": float((blk(PS[m]) == blk(TS[m])).mean()),
        "shape_acc": float((PS[m] == TS[m]).mean()),
    }
out["per_colour_block"] = per_block

# ---- 2. per true shape ----
per_shape = {}
for s in range(10):
    m = TS == s
    modal = int(np.bincount(PS[m], minlength=10).argmax())
    per_shape[SHP[s]] = {
        "n": int(m.sum()),
        "acc": float((PS[m] == s).mean()),
        "pred_in_colour_block": float((blk(PS[m]) == blk(TC[m])).mean()),
        "modal_prediction": SHP[modal],
        "modal_freq": float((PS[m] == modal).mean()),
    }
out["per_true_shape"] = per_shape

# ---- 3. all 80 combinations ----
combos = []
for s in range(10):
    for c in range(10):
        m = (TS == s) & (TC == c)
        if m.sum() == 0:
            continue
        hist = np.bincount(PS[m], minlength=10)
        modal = int(hist.argmax())
        combos.append({
            "true_shape": SHP[s], "colour": COL[c], "n": int(m.sum()),
            "modal_prediction": SHP[modal],
            "modal_freq": float(hist[modal] / m.sum()),
            "pred_in_colour_block": float((blk(PS[m]) == c // 2).mean()),
            "acc": float((PS[m] == s).mean()),
            "colour_block_shapes": [SHP[2 * (c // 2)], SHP[2 * (c // 2) + 1]],
        })
combos.sort(key=lambda r: -r["modal_freq"])
out["combinations"] = combos
out["n_deterministic_combos"] = sum(1 for r in combos if r["modal_freq"] == 1.0)

path = os.path.join(RES, "probe_shortcut_anatomy.json")
json.dump(out, open(path, "w"), indent=1)
print(f"column check: {column_check}")
print(f"deterministic combos (modal_freq=1.0): {out['n_deterministic_combos']}/80")
for name, d in per_block.items():
    print(f"  {name:>14}: proxy {d['pred_in_colour_block_proxy']:.3f}  acc {d['shape_acc']:.3f}")
print(f"Saved -> {path}")
