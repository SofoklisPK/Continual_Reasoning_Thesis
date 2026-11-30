"""G10: label-parsimonious bridged bottom-up — concept anchors + same_object label ONLY.

Arms (concept-supervision sweep, user gate naming 2026-08-07):
  G10A  c_sup = 1.0   (full concept supervision)
  G10B  c_sup = 0.01  (1% dense anchors — the COOL-comparable headline arm)
  G10C  c_sup = 0.10  (10%)
(Canonical script; supersedes g9c_anchored.py, whose seed-42 pilot outputs were
re-tagged g10a/b/c_s42.* — identical engine, only the gate naming changed.)

Supervision regime (user spec 2026-08-07): the same_shape/same_colour pair
labels are NOT used anywhere (rules 21-24 excluded entirely). Label information
enters at exactly two places:
  - concept anchors: rules 1-20, with dense concept annotation kept on only a
    c_sup fraction of training examples (COOL's D1 regime; masked examples get
    concepts=-1 and never match any concept rule's grounding selector);
  - the top: NEW rules 31-32 supervise same_object directly from its binary
    label (Forall same_object_pairs: same_object; Forall diff: Not(same_object))
    — the first direct label supervision same_object has ever had in this
    trainer (previously it learned only through the composition axioms).
Everything between is logic: bridge 27-30 (concept<->relational biconditionals,
from g9_bridged_bottom_up) + composition 25-26 (relational->object). Gradient
path for the unlabeled mass: same_object label -> composition -> relational
predicates -> bridge -> concept heads.

Comparability caveat (flagged, user to decide): COOL's Y is the 4-class pair
label, which is strictly more informative than the binary same_object bit
(their Y distinguishes shape-only from colour-only disagreement; the negative
side of ours is a weak disjunction "not both same"). In LTN's fuzzy semantics,
routing the full 4-class Y "through logic" is extensionally identical to the
label-masked subset axioms 21-24, so the binary-top regime is the strictest
meaningful parsimony; a 4-class-routed variant (= restoring 21-24) is the
COOL-equivalent upper bound and already exists as G9b.

Data schedule: block-incremental (G8 regime, task b + replay buffer), the
COOL-analogue support. Arms differ only in c_sup.

Usage: python g10_anchored.py <arm|c_sup> <seed> [epochs] [buf_per_task]
  arm letters a|b|c map to c_sup 1.0|0.01|0.10; a float is accepted directly.
  e.g. python g10_anchored.py b 42 40 50
Output: g10<arm>_s<seed>.json + .pt
"""
import sys, os, json
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); sys.path.insert(0, HERE); os.chdir(CLE)

ARM_CSUP = {"a": 1.0, "b": 0.01, "c": 0.10}
_arg = sys.argv[1] if len(sys.argv) > 1 else "b"
C_SUP = ARM_CSUP.get(_arg.lower(), None)
if C_SUP is None:
    C_SUP = float(_arg)
ARM_LETTER = {1.0: "a", 0.01: "b", 0.10: "c"}.get(C_SUP, f"csup{int(C_SUP*100):02d}")
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
BUF_PER_TASK = int(sys.argv[4]) if len(sys.argv) > 4 else 50
LR = float(sys.argv[5]) if len(sys.argv) > 5 else 3e-4
DROPOUT = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
HIDDEN = int(sys.argv[7]) if len(sys.argv) > 7 else 64
# config tag for output filenames: only non-default knobs appear
TAG = f"e{EPOCHS}_b{BUF_PER_TASK}" \
    + (f"_lr{LR:g}" if LR != 3e-4 else "") \
    + (f"_do{DROPOUT:g}" if DROPOUT != 0.5 else "") \
    + (f"_h{HIDDEN}" if HIDDEN != 64 else "")

sys.argv = [sys.argv[0]]  # imported modules parse argv at import
import clevr_dataset
from g9_bridged_bottom_up import BridgedBottomUp, shape_proxy_ood
from ood_diagnostic import probe

# active rules: concept anchors 1-20, composition 25-26, bridge 27-30, object label 31-32.
# NO 21-24 (same_shape/same_colour pair labels are never used).
ACTIVE_RULES = list(range(1, 21)) + [25, 26, 27, 28, 29, 30, 31, 32]


class AnchoredBottomUp(BridgedBottomUp):
    """Bridged KB, same_object-label-only top supervision, c_sup concept anchors,
    block-incremental data."""

    def __init__(self, config):
        super().__init__(config)

    def _build_rule_mapping(self, variables):
        rule_mapping = super()._build_rule_mapping(variables)
        for r in (21, 22, 23, 24):           # pair-label supervision excluded
            rule_mapping.pop(r, None)
        if 'same_object_pairs' in variables:  # 31: top label, positive
            rule_mapping[31] = (variables['same_object_pairs'], lambda x: self.same_object(x))
        if 'diff_object_pairs' in variables:  # 32: top label, negative
            rule_mapping[32] = (variables['diff_object_pairs'], lambda x: self.Not(self.same_object(x)))
        return rule_mapping

    @staticmethod
    def _apply_csup(dataset, rng):
        """COOL-D1-style dense anchors: keep concept labels on a c_sup fraction."""
        mask = rng.rand(len(dataset.concept_mask)) > C_SUP
        dataset.concept_mask[mask] = True  # True = concepts hidden (-1)
        kept = int((~dataset.concept_mask).sum())
        print(f"  c_sup={C_SUP}: {kept}/{len(dataset.concept_mask)} examples keep concept labels", flush=True)

    @torch.no_grad()
    def _probe_concepts_by_block(self):
        """Light per-stage probe: TEST concept accuracy overall and per block.
        Distinguishes undertraining (never rises) from cross-block interference
        (each block's accuracy rises in its own stage, decays in later stages)."""
        self.color_net.eval(); self.shape_net.eval()
        dl = torch.utils.data.DataLoader(self.dataset_test, batch_size=256, shuffle=False)
        ts, tc, ps, pc = [], [], [], []
        for batch in dl:
            imgs = batch[0].to(self.device); cc = batch[2]
            for crop, s_col, c_col in ((imgs[:, :, :, :28], 0, 1), (imgs[:, :, :, 28:], 2, 3)):
                ts.append(cc[:, s_col].numpy()); tc.append(cc[:, c_col].numpy())
                ps.append(self.shape_net(crop).argmax(-1).cpu().numpy())
                pc.append(self.color_net(crop).argmax(-1).cpu().numpy())
        self.color_net.train(); self.shape_net.train()
        ts, tc, ps, pc = map(np.concatenate, (ts, tc, ps, pc))
        out = {"shape_acc": float((ps == ts).mean()), "colour_acc": float((pc == tc).mean())}
        for b in range(5):
            m = ts // 2 == b
            out[f"shape_acc_block{b}"] = float((ps[m] == ts[m]).mean())
        return out

    def train_all(self):
        rng = np.random.RandomState(SEED)
        task_sets = [clevr_dataset.CLEVR(self.datapath, t, "train", False) for t in range(5)]
        for ds in task_sets:
            self._apply_csup(ds, rng)
        buffer_parts = []
        self.stage_trace = []
        for b, ds in enumerate(task_sets):
            self.dataloader_train = torch.utils.data.DataLoader(
                torch.utils.data.ConcatDataset([ds] + buffer_parts),
                batch_size=self.batch_size, shuffle=True)
            print(f"[G10] stage {b+1}/5: task{b+1} ({len(ds)}) + buffer "
                  f"({sum(len(p) for p in buffer_parts)})", flush=True)
            self.train_stage(new_rules=ACTIVE_RULES, stage_name=f"block_{b}")
            snap = self._probe_concepts_by_block()
            snap["after_stage"] = b
            self.stage_trace.append(snap)
            print(f"  [trace] after block {b}: shape {snap['shape_acc']:.3f} colour {snap['colour_acc']:.3f} "
                  f"per-block " + " ".join(f"{snap[f'shape_acc_block{i}']:.2f}" for i in range(5)), flush=True)
            keep = rng.choice(len(ds), size=min(BUF_PER_TASK, len(ds)), replace=False)
            buffer_parts.append(torch.utils.data.Subset(ds, keep.tolist()))


if __name__ == "__main__":
    print(f"G10{ARM_LETTER.upper()} c_sup={C_SUP} seed={SEED} epochs/stage={EPOCHS} cuda={torch.cuda.is_available()}", flush=True)
    cfg = {"image_size": 28, "seed": SEED, "learning_rate": LR, "epochs_per_stage": EPOCHS,
           "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "concept_groups",
           "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
           "replay_mode": "relational", "hidden_channels": HIDDEN, "dropout": DROPOUT}
    t = AnchoredBottomUp(cfg)
    t.train_all()

    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"arm": f"g10{ARM_LETTER}_anchored_staged", "c_sup": C_SUP, "seed": SEED,
               "epochs_per_stage": EPOCHS, "buf_per_task": BUF_PER_TASK,
               "learning_rate": LR, "dropout": DROPOUT, "hidden_channels": HIDDEN,
               "rules_active": ACTIVE_RULES, "stage_trace": t.stage_trace,
               "test": probe(t, t.dataset_test, True),
               "ood": probe(t, ood, True),
               "ood_shape_proxy": shape_proxy_ood(t, ood)}
    torch.save({"color_net": t.color_net.state_dict(), "shape_net": t.shape_net.state_dict(),
                "same_color": t.same_color_net.state_dict(), "same_shape": t.same_shape_net.state_dict(),
                "same_object": t.same_object_net.state_dict()},
               os.path.join(OUT, f"g10{ARM_LETTER}_{TAG}_s{SEED}.pt"))
    path = os.path.join(OUT, f"g10{ARM_LETTER}_{TAG}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=1)
    print(json.dumps({k: results[k] for k in ("ood", "ood_shape_proxy")}, indent=1), flush=True)
    print(f"Saved -> {path}", flush=True)
