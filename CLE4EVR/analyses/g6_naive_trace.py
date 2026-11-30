"""G6 (paper gate, papers/paper4_outline.md): trace the middle-up NAIVE-mode
collapse mechanism stage by stage.

The thesis previously attributed the naive F1=0 collapse to a shared CNN
backbone; the middle-up predicates are in fact three independent networks
(tracker M18). Candidate mechanism now stated in the thesis: the composition-only
final stage (rules 5-6, two implications) admits degenerate solutions once the
grounding rules 1-4 are dropped — rule 6's antecedent (not-A or not-B) is widely
true, forcing not-C everywhere (all-different), and rule 5 can be satisfied by
pushing the antecedents down rather than the consequent up.

This script measures that directly: per stage, per predicate, mean output on
the positive and negative ground-truth subsets of the test split, plus the full
probe; within stage 3, an epoch-level trajectory of the same quantities.
Predictions if the mechanism is right: colour survives stage 2 untouched
(independent nets, no coupling rules yet); during stage 3 same_object's mean
output collapses toward 0 on BOTH subsets, and the antecedent predicates'
outputs drift down as rule 5 falsifies its antecedent.

Usage: python g6_naive_trace.py <epochs> <seed>
Output: g6_naive_trace_e{epochs}_s{seed}.json
"""
import sys, os, json
import numpy as np, torch, ltn

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE); sys.path.insert(0, HERE); os.chdir(CLE)
import CLE4EVR_CR_trainer_middle_up as MU
from ood_diagnostic import probe

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
POS = {"shape": (1, 3), "color": (2, 3), "object": (3,)}


@torch.no_grad()
def mean_outputs(trainer):
    """Mean raw output of each relational predicate on GT-positive / GT-negative test pairs."""
    for m in (trainer.same_shape.model, trainer.same_color.model, trainer.same_object.model):
        m.eval()
    sums = {k: [0.0, 0, 0.0, 0] for k in POS}  # pos_sum, pos_n, neg_sum, neg_n
    dl = torch.utils.data.DataLoader(trainer.dataset_test, batch_size=256, shuffle=False)
    for batch in dl:
        imgs = batch[0].to(trainer.device)
        label = np.asarray(batch[1])
        for k, mdl in (("shape", trainer.same_shape), ("color", trainer.same_color),
                       ("object", trainer.same_object)):
            v = mdl(ltn.Variable("x", imgs)).value.detach().cpu().numpy().reshape(-1)
            g = np.zeros_like(label, bool)
            for c in POS[k]:
                g |= (label == c)
            sums[k][0] += float(v[g].sum()); sums[k][1] += int(g.sum())
            sums[k][2] += float(v[~g].sum()); sums[k][3] += int((~g).sum())
    for m in (trainer.same_shape.model, trainer.same_color.model, trainer.same_object.model):
        m.train()
    return {k: {"mean_pos": s[0] / s[1], "mean_neg": s[2] / s[3]} for k, s in sums.items()}


def middle_cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "naive",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "early_stopping": False}


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED}", flush=True)
    t = MU.CLE4EVR_CR_trainer_middle_up(middle_cfg())
    results = {"epochs": EPOCHS, "seed": SEED, "stages": {}, "stage3_trajectory": []}

    # Stages 1-2 exactly as the trainer's naive mode runs them
    t.train_stage(new_kb_list=[1, 2])
    results["stages"]["after_stage1_colour"] = {
        "mean_outputs": mean_outputs(t), "probe_test": probe(t, t.dataset_test, False)}
    print("stage1 done", flush=True)

    t.train_stage(new_kb_list=[3, 4])
    results["stages"]["after_stage2_shape"] = {
        "mean_outputs": mean_outputs(t), "probe_test": probe(t, t.dataset_test, False)}
    print("stage2 done", flush=True)

    # Stage 3 replicated manually (identical to train_stage: fresh Adam, same loop)
    # so predicate outputs can be traced within the stage.
    t.optimizer = torch.optim.Adam(t.get_parameters(), lr=t.lr)
    t.SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=5))
    for epoch in range(EPOCHS):
        for batch_data in t.dataloader_train:
            t.optimizer.zero_grad()
            sat_level, _ = t.calculate_rules(batch_data, new_rules_list=[5, 6], old_rules_list=None)
            loss = 1 - sat_level
            loss.backward()
            t.optimizer.step()
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            snap = {"epoch": epoch, "sat_level": float(sat_level),
                    "mean_outputs": mean_outputs(t)}
            results["stage3_trajectory"].append(snap)
            mo = snap["mean_outputs"]
            print(f"stage3 e{epoch}: sat={snap['sat_level']:.3f} "
                  f"obj(pos={mo['object']['mean_pos']:.3f},neg={mo['object']['mean_neg']:.3f}) "
                  f"shape(pos={mo['shape']['mean_pos']:.3f}) colour(pos={mo['color']['mean_pos']:.3f})",
                  flush=True)

    results["stages"]["after_stage3_composition"] = {
        "mean_outputs": mean_outputs(t), "probe_test": probe(t, t.dataset_test, False)}

    path = os.path.join(OUT, f"g6_naive_trace_e{EPOCHS}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=2)
    print(f"Saved -> {path}", flush=True)
