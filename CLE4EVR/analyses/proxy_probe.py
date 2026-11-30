"""Decisive mechanism probe: is the shape concept head using COLOUR as a proxy?

Training combos are block-diagonal: floor(shape/2) == floor(colour/2) (20/100 combos).
OOD combos are exactly the complement: on EVERY OOD object, the true shape's block
differs from the colour's block. Therefore:
  - a GENUINE shape classifier puts its prediction in the TRUE shape block;
  - a COLOUR-PROXY classifier puts its prediction in the COLOUR's block.
The two are mutually exclusive on OOD. We measure both rates from the saved weights
(no retraining), plus the full block-level confusion, for all 3 seeds.
Control: the colour head on the same objects (should track true colour).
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

ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
dl = torch.utils.data.DataLoader(ood, batch_size=256, shuffle=False)

summary = {}
for seed in SEEDS:
    ckpt = torch.load(os.path.join(RES, f"bottom_relational_e{100}_s{seed}.pt"), map_location=DEV)
    color_net = ConceptCNN(concepts=T.COLORS, hidden_channels=64, dropout=0.5).to(DEV)
    shape_net = ConceptCNN(concepts=T.SHAPES, hidden_channels=64, dropout=0.5).to(DEV)
    color_net.load_state_dict(ckpt["color_net"]); shape_net.load_state_dict(ckpt["shape_net"])
    color_net.eval(); shape_net.eval()

    true_shape, true_col, pred_shape, pred_col = [], [], [], []
    with torch.no_grad():
        for batch in dl:
            imgs = batch[0].to(DEV); concepts = batch[2].to(DEV)  # [shape_L,col_L,shape_R,col_R]
            for crop, s_col, c_col in ((imgs[:, :, :, :28], 0, 1), (imgs[:, :, :, 28:], 2, 3)):
                true_shape.append(concepts[:, s_col].cpu().numpy())
                true_col.append(concepts[:, c_col].cpu().numpy())
                pred_shape.append(shape_net(crop).argmax(-1).cpu().numpy())
                pred_col.append(color_net(crop).argmax(-1).cpu().numpy())
    ts = np.concatenate(true_shape); tc = np.concatenate(true_col)
    ps = np.concatenate(pred_shape); pc = np.concatenate(pred_col)
    blk = lambda a: a // 2

    res = {
        "n_objects": int(len(ts)),
        "shape_acc": float((ps == ts).mean()),
        "colour_acc": float((pc == tc).mean()),
        # mutually exclusive on OOD:
        "pred_shape_in_TRUE_shape_block": float((blk(ps) == blk(ts)).mean()),
        "pred_shape_in_COLOUR_block (proxy)": float((blk(ps) == blk(tc)).mean()),
        "pred_shape_in_OTHER_block": float(((blk(ps) != blk(ts)) & (blk(ps) != blk(tc))).mean()),
        # control: colour head block behaviour
        "pred_colour_in_TRUE_colour_block": float((blk(pc) == blk(tc)).mean()),
        "pred_colour_in_SHAPE_block": float((blk(pc) == blk(ts)).mean()),
        # sanity: OOD guarantees true blocks differ
        "frac_true_blocks_equal (must be 0)": float((blk(ts) == blk(tc)).mean()),
    }
    summary[seed] = res
    print(f"\n===== seed {seed} =====")
    for k, v in res.items():
        print(f"  {k:<42} {v:.4f}" if isinstance(v, float) else f"  {k:<42} {v}")

# aggregate
print("\n===== 3-seed mean =====")
keys = [k for k in summary[SEEDS[0]] if k != "n_objects"]
agg = {}
for k in keys:
    vals = [summary[s][k] for s in SEEDS]
    agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    print(f"  {k:<42} {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

out = os.path.join(RES, "proxy_probe_ood.json")
json.dump({"per_seed": summary, "aggregate": agg}, open(out, "w"), indent=2)
print(f"\nSaved -> {out}")
