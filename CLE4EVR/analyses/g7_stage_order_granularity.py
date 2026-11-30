"""G7: does stage ORDER or stage GRANULARITY change the confound shortcut?

Question (2026-08-07 session): the shape concept head learns colour as a proxy
(block-diagonal confound) in both staged and joint training. Three untested
regimes could in principle modulate WHICH feature wins or HOW hard the collapse:

  arm bottom_reversed   bottom-up, concept_groups order REVERSED:
                        shapes -> colours -> rel_shape -> rel_colour -> composition.
                        If entrenchment order mattered (colours learned first in
                        the standard order), reversing it would shift the proxy.
  arm middle_reversed   middle-up two_per_stage REVERSED: rel_shape [3,4] ->
                        rel_colour [1,2] -> composition [5,6]. Tests order at the
                        relational level (c_sup=0).
  arm bottom_incremental  bottom-up mode="incremental": 26 stages, ONE rule per
                        stage (each colour, each shape, each relational rule its
                        own stage), replay_mode="full" so under-rehearsal
                        (the Part C forgetting mechanism) is excluded and the
                        arm isolates granularity itself.

Identifiability prediction: none of these change the shortcut (the proxy and the
true function agree on the whole training support; ordering changes the path,
not the optimum set). Degree/entrenchment MAY shift. Probes: ood_diagnostic's
probe() on TEST+OOD, plus the shape-head colour-block proxy rate on OOD.

Usage: python g7_stage_order_granularity.py <arm> <seed> [epochs_per_stage]
  defaults: epochs 40 (bottom_reversed), 100 (middle_reversed), 20 (bottom_incremental)
Output: g7_<arm>_s<seed>.json + g7_<arm>_s<seed>.pt (gitignored)
"""
import sys, os, json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); sys.path.insert(0, HERE); os.chdir(CLE)

ARM = sys.argv[1] if len(sys.argv) > 1 else "bottom_reversed"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
DEFAULT_EPOCHS = {"bottom_reversed": 40, "middle_reversed": 100, "bottom_incremental": 20}
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_EPOCHS[ARM]

sys.argv = [sys.argv[0]]  # ood_diagnostic parses argv at import
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
import CLE4EVR_CR_trainer_middle_up as MU
from ood_diagnostic import probe

blk = lambda a: a // 2


class BottomReversed(B.CLE4EVR_CR_trainer_bottom_up_clean):
    """concept_groups with the attribute order swapped at every level."""

    def train_all(self):
        color_rules = list(range(1, 11))
        shape_rules = list(range(11, 21))
        learned = []
        self.train_stage(new_rules=shape_rules, stage_name="shapes")
        learned.extend(shape_rules)
        self.train_stage(new_rules=color_rules, old_rules=learned.copy(), stage_name="colors")
        learned.extend(color_rules)
        self.train_stage(new_rules=[23, 24], old_rules=learned.copy(), stage_name="rel_shape")
        learned.extend([23, 24])
        self.train_stage(new_rules=[21, 22], old_rules=learned.copy(), stage_name="rel_color")
        learned.extend([21, 22])
        self.train_stage(new_rules=[25, 26], old_rules=learned.copy(), stage_name="composition")


class MiddleReversed(MU.CLE4EVR_CR_trainer_middle_up):
    """two_per_stage with rel_shape before rel_colour."""

    def train_all(self):
        self.train_stage(new_kb_list=[3, 4])
        self.train_stage(new_kb_list=[1, 2], old_rules_list=[3, 4])
        self.train_stage(new_kb_list=[5, 6], old_rules_list=[1, 2, 3, 4])


def bottom_cfg(mode, replay):
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": mode,
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "replay_mode": replay, "hidden_channels": 64, "dropout": 0.5}


def middle_cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "two_per_stage",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "early_stopping": False}


@torch.no_grad()
def shape_proxy_ood(trainer, ood):
    """Shape-head block behaviour on OOD (the proxy signature)."""
    sn = trainer.shape_net; sn.eval()
    dl = torch.utils.data.DataLoader(ood, batch_size=256, shuffle=False)
    ts, tc, ps = [], [], []
    for batch in dl:
        imgs = batch[0].to(trainer.device); cc = batch[2]
        for crop, s_col, c_col in ((imgs[:, :, :, :28], 0, 1), (imgs[:, :, :, 28:], 2, 3)):
            ts.append(cc[:, s_col].numpy()); tc.append(cc[:, c_col].numpy())
            ps.append(sn(crop).argmax(-1).cpu().numpy())
    ts, tc, ps = map(np.concatenate, (ts, tc, ps))
    return {
        "shape_acc": float((ps == ts).mean()),
        "pred_in_colour_block_proxy": float((blk(ps) == blk(tc)).mean()),
        "pred_in_true_shape_block": float((blk(ps) == blk(ts)).mean()),
    }


if __name__ == "__main__":
    print(f"G7 arm={ARM} seed={SEED} epochs/stage={EPOCHS} cuda={torch.cuda.is_available()}", flush=True)
    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"arm": ARM, "seed": SEED, "epochs_per_stage": EPOCHS}

    if ARM == "bottom_reversed":
        t = BottomReversed(bottom_cfg("concept_groups", "relational")); t.train_all()
        results["test"] = probe(t, t.dataset_test, True)
        results["ood"] = probe(t, ood, True)
        results["ood_shape_proxy"] = shape_proxy_ood(t, ood)
        ckpt = {"color_net": t.color_net.state_dict(), "shape_net": t.shape_net.state_dict(),
                "same_color": t.same_color_net.state_dict(), "same_shape": t.same_shape_net.state_dict(),
                "same_object": t.same_object_net.state_dict()}
    elif ARM == "bottom_incremental":
        t = B.CLE4EVR_CR_trainer_bottom_up_clean(bottom_cfg("incremental", "full")); t.train_all()
        results["test"] = probe(t, t.dataset_test, True)
        results["ood"] = probe(t, ood, True)
        results["ood_shape_proxy"] = shape_proxy_ood(t, ood)
        ckpt = {"color_net": t.color_net.state_dict(), "shape_net": t.shape_net.state_dict(),
                "same_color": t.same_color_net.state_dict(), "same_shape": t.same_shape_net.state_dict(),
                "same_object": t.same_object_net.state_dict()}
    elif ARM == "middle_reversed":
        t = MiddleReversed(middle_cfg()); t.train_all()
        results["test"] = probe(t, t.dataset_test, False)
        results["ood"] = probe(t, ood, False)
        ckpt = {"same_color": t.same_color.model.state_dict(), "same_shape": t.same_shape.model.state_dict(),
                "same_object": t.same_object.model.state_dict()}
    else:
        raise SystemExit(f"unknown arm {ARM}")

    torch.save(ckpt, os.path.join(OUT, f"g7_{ARM}_s{SEED}.pt"))
    path = os.path.join(OUT, f"g7_{ARM}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in results.items() if k != "test"}, indent=1), flush=True)
    print(f"Saved -> {path}", flush=True)
