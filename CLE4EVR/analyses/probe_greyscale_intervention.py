"""Greyscale intervention: causal test of the colour confounder (EVAL-ONLY).

If the shape head's in-distribution accuracy (0.983) is carried by colour
features rather than geometry, deleting chroma from the IN-DISTRIBUTION test
images should collapse it. Measured on the 3 saved bottom-up seeds:

  original : shape acc ~0.98, block choice ~1.00, within-block 2-way ~0.98
  greyscale: shape acc ~0.43, block choice ~0.47, within-block 2-way ~0.93

Decomposition established: shape_pred = [colour-driven block gate] x
[geometry-driven within-block 2-way tie-break]. The gate collapses without
chroma; the tie-break survives. The OOD collapse and the greyscale collapse are
the same lesion reached by two different interventions.

Also evaluates the RELATIONAL heads under greyscale (same pairs): the pair-level
task is label-unconfounded (phi(same_shape, same_colour) ~= 0 on train/test), so
any drop there is chroma-as-useful-feature plus input novelty, not a shortcut.

Caveat: greyscale images are themselves novel inputs; the argument rests on the
DISSOCIATION (gate collapses, tie-break survives), not on the raw drop.

Usage: python probe_greyscale_intervention.py       (no args; reads saved *.pt)
Output: probe_greyscale_intervention.json
"""
import sys, os, json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
RES = RESULTS
sys.path.insert(0, CLE); os.chdir(CLE)
import clevr_dataset
from CLE4EVR_CR_trainer_bottom_up_clean import (
    ConceptCNN, RelationalCNN, CLE4EVR_CR_trainer_bottom_up_clean as T)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 7]
COL, SHP = T.COLORS, T.SHAPES
blk = lambda a: a // 2
POS = {"same_shape": (1, 3), "same_color": (2, 3), "same_object": (3,)}

test = clevr_dataset.CLEVR("clevr_rcnn_pretrained", 0, "test", True)
dl = torch.utils.data.DataLoader(test, batch_size=256, shuffle=False)


def evaluate(ckpt, grey):
    shape_net = ConceptCNN(concepts=SHP, hidden_channels=64, dropout=0.5).to(DEV)
    color_net = ConceptCNN(concepts=COL, hidden_channels=64, dropout=0.5).to(DEV)
    rel = {k: RelationalCNN(hidden_channels=64, dropout=0.5).to(DEV)
           for k in ("same_color", "same_shape", "same_object")}
    shape_net.load_state_dict(ckpt["shape_net"]); color_net.load_state_dict(ckpt["color_net"])
    for k in rel:
        rel[k].load_state_dict(ckpt[k])
    for m in [shape_net, color_net, *rel.values()]:
        m.eval()

    ts, tc, ps, pc = [], [], [], []
    rp = {k: [] for k in rel}
    labels = []
    with torch.no_grad():
        for batch in dl:
            imgs = batch[0].to(DEV)
            if grey:
                lum = (0.299 * imgs[:, 0] + 0.587 * imgs[:, 1] + 0.114 * imgs[:, 2]).unsqueeze(1)
                imgs = lum.repeat(1, 3, 1, 1)
            cc = batch[2]; labels.append(np.asarray(batch[1]))
            for k in rel:
                rp[k].append(rel[k](imgs).view(-1).cpu().numpy() > 0.5)
            for crop, s_col, c_col in ((imgs[:, :, :, :28], 0, 1), (imgs[:, :, :, 28:], 2, 3)):
                ts.append(cc[:, s_col].numpy()); tc.append(cc[:, c_col].numpy())
                ps.append(shape_net(crop).argmax(-1).cpu().numpy())
                pc.append(color_net(crop).argmax(-1).cpu().numpy())
    ts, tc, ps, pc = map(np.concatenate, (ts, tc, ps, pc))
    label = np.concatenate(labels)

    in_blk = blk(ps) == blk(ts)
    res = {
        "shape_acc": float((ps == ts).mean()),
        "colour_acc": float((pc == tc).mean()),
        "shape_pred_in_true_block": float(in_blk.mean()),
        "shape_2way_acc_within_block": float((ps == ts)[in_blk].mean()),
    }
    for k in rel:
        gt = np.isin(label, POS[k])
        res[f"relational_{k}_acc"] = float((np.concatenate(rp[k]) == gt).mean())
    return res


out = {"seeds": SEEDS, "split": "in-distribution test (2238 pairs)", "per_seed": {}}
for seed in SEEDS:
    ckpt = torch.load(os.path.join(RES, f"bottom_relational_e100_s{seed}.pt"), map_location=DEV)
    out["per_seed"][seed] = {"original": evaluate(ckpt, False), "greyscale": evaluate(ckpt, True)}
    print(f"seed {seed} done")

agg = {}
for cond in ("original", "greyscale"):
    agg[cond] = {}
    for k in out["per_seed"][SEEDS[0]][cond]:
        vals = [out["per_seed"][s][cond][k] for s in SEEDS]
        agg[cond][k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}
out["aggregate"] = agg

path = os.path.join(RES, "probe_greyscale_intervention.json")
json.dump(out, open(path, "w"), indent=1)
print(f"\n{'metric':<34} {'original':>16} {'greyscale':>16}")
for k in agg["original"]:
    o, g = agg["original"][k], agg["greyscale"][k]
    print(f"{k:<34} {o['mean']:>8.3f}+/-{o['sd']:.3f} {g['mean']:>8.3f}+/-{g['sd']:.3f}")
print(f"Saved -> {path}")
