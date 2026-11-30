"""G9: TRUE bottom-up — bridge axioms connecting concepts to relational predicates.

The as-built bottom-up KB is two supervision islands (user diagnosis 2026-08-07):
concept rules 1-20 (annotation-supervised) and relational rules 21-26
(pair-label-supervised) share no axiom, so concept quality cannot influence the
evaluated predictions and pair-level (unconfounded) signal cannot reach the
concept heads. G9 adds the missing bridge as SOFT biconditional axioms on the
LEARNED relational predicates (keeping LTN's neural-grounding ethos — the
predicates stay learned; the axioms constrain them; contrast with the earlier-
rejected hard-composition variant):

  overlap_shape(p)  := sum_k softmax(shape_net(left))_k * softmax(shape_net(right))_k
  rule 27: Forall p: overlap_shape(p)  -> same_shape(p)
  rule 28: Forall p: same_shape(p)  -> overlap_shape(p)
  rule 29/30: same for colour.

(The overlap grounding is the probabilistic exists-k AndProd — the same form as
the HELIX CLE4EVR-port coupling energy.) Gradients now flow BOTH ways: pair
labels pull concept heads via 28/30; annotations pull relational nets via 27/29.

Arms (completing the 2x2 factorial {pooled, block-staged data} x {no bridge, bridge}):
  g9a_bridged_pooled  concept_groups staging + bridge rules (shape bridge joins
                      the rel_shape stage, colour bridge the rel_colour stage),
                      pooled data. Registered prediction: shortcut PERSISTS
                      (extensional equivalence — the hybrid satisfies the bridge
                      in-distribution, concept-composed same_shape TEST = 0.972).
  g9b_bridged_staged  bridge + G8's block-incremental data (+ buffer). The
                      COOL-equivalent inside CR: support intervention fixes
                      feature selection (Break 1), bridge fixes consumption/
                      consistency (Break 2). Registered prediction: this is the
                      only cell where concept robustness AND label OOD improve
                      together.

Usage: python g9_bridged_bottom_up.py <arm> <seed> [epochs] [buf_per_task]
  arms: g9a_bridged_pooled | g9b_bridged_staged   (defaults: e40, buffer 50)
Output: g9_<arm>_s<seed>.json + .pt
"""
import sys, os, json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); sys.path.insert(0, HERE); os.chdir(CLE)

ARM = sys.argv[1] if len(sys.argv) > 1 else "g9a_bridged_pooled"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
BUF_PER_TASK = int(sys.argv[4]) if len(sys.argv) > 4 else 50

sys.argv = [sys.argv[0]]
import ltn
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
from ood_diagnostic import probe

blk = lambda a: a // 2


class BridgedBottomUp(B.CLE4EVR_CR_trainer_bottom_up_clean):
    """Adds soft biconditional bridge axioms (rules 27-30) between the concept
    heads and the learned relational predicates."""

    def __init__(self, config):
        super().__init__(config)

        def overlap(net):
            def f(x):  # x: pair images [B,3,28,56]
                pl = torch.softmax(net(x[:, :, :, :28]), dim=-1)
                pr = torch.softmax(net(x[:, :, :, 28:]), dim=-1)
                return (pl * pr).sum(-1)
            return f

        self.shape_overlap = ltn.Predicate(func=overlap(self.shape_net))
        self.color_overlap = ltn.Predicate(func=overlap(self.color_net))

    def _build_rule_mapping(self, variables):
        rule_mapping = super()._build_rule_mapping(variables)
        if 'pairs' in variables:
            v = variables['pairs']
            rule_mapping[27] = (v, lambda x: self.Implies(self.shape_overlap(x), self.same_shape(x)))
            rule_mapping[28] = (v, lambda x: self.Implies(self.same_shape(x), self.shape_overlap(x)))
            rule_mapping[29] = (v, lambda x: self.Implies(self.color_overlap(x), self.same_color(x)))
            rule_mapping[30] = (v, lambda x: self.Implies(self.same_color(x), self.color_overlap(x)))
        return rule_mapping


class BridgedPooled(BridgedBottomUp):
    """concept_groups staging, bridge rules joining their attribute's relational stage."""

    def train_all(self):
        color_rules = list(range(1, 11)); shape_rules = list(range(11, 21))
        learned = []
        self.train_stage(new_rules=color_rules, stage_name="colors"); learned += color_rules
        self.train_stage(new_rules=shape_rules, old_rules=learned.copy(), stage_name="shapes"); learned += shape_rules
        self.train_stage(new_rules=[21, 22, 29, 30], old_rules=learned.copy(), stage_name="rel_color"); learned += [21, 22, 29, 30]
        self.train_stage(new_rules=[23, 24, 27, 28], old_rules=learned.copy(), stage_name="rel_shape"); learned += [23, 24, 27, 28]
        self.train_stage(new_rules=[25, 26], old_rules=learned.copy(), stage_name="composition")


class BridgedJoint(BridgedBottomUp):
    """Joint control for the connected knowledge base: all 30 axioms from the
    first step, pooled data. Completes the staged-vs-joint pair for the
    bottom-up approach after the unconnected arms were excluded from the paper
    (2026-08-10 restructure)."""

    def train_all(self):
        self.train_stage(new_rules=list(range(1, 31)), stage_name="all")


class BridgedDataStaged(BridgedBottomUp):
    """All 30 rules every stage; block-incremental data with replay buffer (G8 regime)."""

    def train_all(self):
        all_rules = list(range(1, 31))
        rng = np.random.RandomState(SEED)
        task_sets = [clevr_dataset.CLEVR(self.datapath, t, "train", False) for t in range(5)]
        buffer_parts = []
        for b, ds in enumerate(task_sets):
            self.dataloader_train = torch.utils.data.DataLoader(
                torch.utils.data.ConcatDataset([ds] + buffer_parts),
                batch_size=self.batch_size, shuffle=True)
            print(f"[G9b] stage {b+1}/5: task{b+1} ({len(ds)}) + buffer "
                  f"({sum(len(p) for p in buffer_parts)})", flush=True)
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
    return {"shape_acc": float((ps == ts).mean()),
            "pred_in_colour_block_proxy": float((blk(ps) == blk(tc)).mean()),
            "pred_in_true_shape_block": float((blk(ps) == blk(ts)).mean())}


if __name__ == "__main__":
    print(f"G9 arm={ARM} seed={SEED} epochs/stage={EPOCHS} cuda={torch.cuda.is_available()}", flush=True)
    replay = "sampled" if ARM.endswith("_sampled") else "relational"
    cfg = {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
           "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
           "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
           "replay_mode": replay, "hidden_channels": 64, "dropout": 0.5}
    arms = {"g9a_bridged_pooled": BridgedPooled, "g9a_sampled": BridgedPooled,
            "g9joint": BridgedJoint, "g9b_bridged_staged": BridgedDataStaged}
    t = arms[ARM](cfg)
    t.train_all()

    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"arm": ARM, "seed": SEED, "epochs_per_stage": EPOCHS,
               "test": probe(t, t.dataset_test, True),
               "ood": probe(t, ood, True),
               "ood_shape_proxy": shape_proxy_ood(t, ood)}
    tag = f"e{EPOCHS}_b{BUF_PER_TASK}"
    torch.save({"color_net": t.color_net.state_dict(), "shape_net": t.shape_net.state_dict(),
                "same_color": t.same_color_net.state_dict(), "same_shape": t.same_shape_net.state_dict(),
                "same_object": t.same_object_net.state_dict()},
               os.path.join(OUT, f"g9_{ARM}_{tag}_s{SEED}.pt"))
    path = os.path.join(OUT, f"g9_{ARM}_{tag}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=1)
    print(json.dumps({k: results[k] for k in ("ood", "ood_shape_proxy")}, indent=1), flush=True)
    print(f"Saved -> {path}", flush=True)
