"""G8: does a DATA-staged (block-incremental) curriculum dissolve the colour-gate
shortcut in the shape concept head?

Motivation (2026-08-07 session): the colour->shape confound exists only when the
5 blocks are POOLED — within one block, colour is ~balanced across the block's 2
shapes (colour-alone within-block accuracy ~53%), so geometry is the only
feature that solves the within-block shape problem. COOL trains task-
incrementally, one block per task (verified from the on-disk task folders:
task b = block b, all 4 combos present) — every training phase they see is an
UNCONFOUNDED shape problem. Our regimes (joint AND all axiom-staged curricula)
train on the pooled data, where the 10-way shape loss is 8/9ths solvable by
chroma routing. Hypothesis: the support schedule, not supervision quantity or
axiom schedule, decides whether the colour gate forms.

Design — single-variable contrast against the g3 joint control:
  - axioms JOINT (all 26 rules active every stage; concept rules for attributes
    absent from a batch auto-skip via the rule_mapping variable check)
  - data STAGED: stage b trains only on task-b images plus a small replay
    buffer of BUF_PER_TASK samples from each prior task (COOL uses buffer 250;
    ours <= 4*BUF_PER_TASK). Buffer samples provide sparse groundings for
    prior-block concept rules — the analogue of COOL's anchors + rehearsal.
  - optimizer resets per stage (trainer convention; known non-factor).

Registered predictions:
  - support-intervention account RIGHT -> shape concept head OOD well above
    0.10 chance and proxy rate well below the pooled-regime ~0.84-0.88.
  - account WRONG (difference lives deeper in DPL's objective) -> shortcut
    profile unchanged; falsifies the G8 mechanism story for COOL.
Reference points: joint pooled (g3): shape OOD 0.045, proxy n/a measured 0.84+;
axiom-staged pooled (concept_groups): 0.095 / 0.837; reversed order: 0.048 / 0.882.

Usage: python g8_data_staged.py <seed> [epochs_per_stage] [buf_per_task]
  defaults: seed 42, epochs 40, buffer 50/task
Output: g8_data_staged_s<seed>.json + .pt
"""
import sys, os, json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); sys.path.insert(0, HERE); os.chdir(CLE)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
BUF_PER_TASK = int(sys.argv[3]) if len(sys.argv) > 3 else 50

sys.argv = [sys.argv[0]]  # ood_diagnostic parses argv at import
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
from ood_diagnostic import probe

blk = lambda a: a // 2


class DataStagedBottomUp(B.CLE4EVR_CR_trainer_bottom_up_clean):
    """Joint axioms, block-incremental data: stage b = task-b images + buffer."""

    def train_all(self):
        all_rules = list(range(1, 27))
        rng = np.random.RandomState(SEED)
        task_sets = [clevr_dataset.CLEVR(self.datapath, t, "train", False) for t in range(5)]
        buffer_parts = []
        for b, ds in enumerate(task_sets):
            stage_data = [ds] + buffer_parts
            self.dataloader_train = torch.utils.data.DataLoader(
                torch.utils.data.ConcatDataset(stage_data),
                batch_size=self.batch_size, shuffle=True)
            n = len(ds) + sum(len(p) for p in buffer_parts)
            print(f"[G8] stage {b+1}/5: task{b+1} ({len(ds)}) + buffer "
                  f"({n - len(ds)}) = {n} samples", flush=True)
            self.train_stage(new_rules=all_rules, stage_name=f"block_{b}")
            keep = rng.choice(len(ds), size=min(BUF_PER_TASK, len(ds)), replace=False)
            buffer_parts.append(torch.utils.data.Subset(ds, keep.tolist()))


@torch.no_grad()
def shape_proxy_ood(trainer, ood):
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
    print(f"G8 data-staged seed={SEED} epochs/stage={EPOCHS} buf/task={BUF_PER_TASK} "
          f"cuda={torch.cuda.is_available()}", flush=True)
    cfg = {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
           "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "baseline",
           "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
           "replay_mode": "relational", "hidden_channels": 64, "dropout": 0.5}
    t = DataStagedBottomUp(cfg)
    t.train_all()

    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"arm": "data_staged", "seed": SEED, "epochs_per_stage": EPOCHS,
               "buf_per_task": BUF_PER_TASK,
               "test": probe(t, t.dataset_test, True),
               "ood": probe(t, ood, True),
               "ood_shape_proxy": shape_proxy_ood(t, ood)}
    tag = f"e{EPOCHS}_b{BUF_PER_TASK}"
    torch.save({"color_net": t.color_net.state_dict(), "shape_net": t.shape_net.state_dict(),
                "same_color": t.same_color_net.state_dict(), "same_shape": t.same_shape_net.state_dict(),
                "same_object": t.same_object_net.state_dict()},
               os.path.join(OUT, f"g8_data_staged_{tag}_s{SEED}.pt"))
    path = os.path.join(OUT, f"g8_data_staged_{tag}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=1)
    print(json.dumps({k: results[k] for k in ("ood", "ood_shape_proxy")}, indent=1), flush=True)
    print(f"Saved -> {path}", flush=True)
