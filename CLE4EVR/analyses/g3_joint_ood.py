"""G3 discriminating experiment (paper gate G3, papers/paper4_outline.md):
does JOINT training produce the same OOD/reasoning-shortcut profile as STAGED CR?

Trains the two joint (mode="baseline") arms — bottom-up (with concept heads,
full concept supervision, all rules in one stage) and middle-up (relational
only, all 6 rules in one stage; the thesis's 91.77% baseline config) — and runs
the identical probes as ood_diagnostic.py on TEST and the 576-image OOD split.
The staged-CR side of the comparison is ood_diagnostic_e100_s{42,123,7}.json.

If the joint profiles match the staged ones (shape-concept collapse, colour
robustness, ~0.59 4-class OOD), the shortcut is an LTN/benchmark finding that
staging neither causes nor cures; if they differ, the difference is a Continual
Reasoning finding and becomes the headline of the paper's OOD section.

Usage: python g3_joint_ood.py <epochs> <seed>   (run from anywhere; paths resolve from this file)
Output: g3_joint_ood_e{epochs}_s{seed}.json + saved state_dicts (gitignored).
"""
import sys, os, json
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CLE = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results"); os.makedirs(RESULTS, exist_ok=True)
OUT = RESULTS
sys.path.insert(0, CLE)
sys.path.insert(0, HERE)
os.chdir(CLE)
import clevr_dataset
import CLE4EVR_CR_trainer_bottom_up_clean as B
import CLE4EVR_CR_trainer_middle_up as MU
from ood_diagnostic import probe  # identical evaluation to the staged-CR diagnostic

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42


def bottom_joint_cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "baseline",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "replay_mode": "relational", "hidden_channels": 64, "dropout": 0.5}


def middle_joint_cfg():
    return {"image_size": 28, "seed": SEED, "learning_rate": 3e-4, "epochs_per_stage": EPOCHS,
            "batch_size": 128, "datapath": "clevr_rcnn_pretrained", "mode": "baseline",
            "wandb_logging": False, "wandb_project": "x", "recall_mode": "uniform",
            "early_stopping": False}


if __name__ == "__main__":
    print(f"cuda={torch.cuda.is_available()} epochs={EPOCHS} seed={SEED}", flush=True)
    ood = clevr_dataset.OOD_CLEVR(base_path="clevr_ood_test_rcnn_pretrained")
    results = {"epochs": EPOCHS, "seed": SEED, "mode": "baseline_joint"}

    tb = B.CLE4EVR_CR_trainer_bottom_up_clean(bottom_joint_cfg()); tb.train_all()
    torch.save({"color_net": tb.color_net.state_dict(), "shape_net": tb.shape_net.state_dict(),
                "same_color": tb.same_color_net.state_dict(), "same_shape": tb.same_shape_net.state_dict(),
                "same_object": tb.same_object_net.state_dict()},
               os.path.join(OUT, f"g3_bottom_joint_e{EPOCHS}_s{SEED}.pt"))
    results["bottom_joint"] = {"test": probe(tb, tb.dataset_test, True), "ood": probe(tb, ood, True)}
    print(json.dumps(results["bottom_joint"], indent=1), flush=True)

    tm = MU.CLE4EVR_CR_trainer_middle_up(middle_joint_cfg()); tm.train_all()
    torch.save({"same_color": tm.same_color.model.state_dict(), "same_shape": tm.same_shape.model.state_dict(),
                "same_object": tm.same_object.model.state_dict()},
               os.path.join(OUT, f"g3_middle_joint_e{EPOCHS}_s{SEED}.pt"))
    results["middle_joint"] = {"test": probe(tm, tm.dataset_test, False), "ood": probe(tm, ood, False)}
    print(json.dumps(results["middle_joint"], indent=1), flush=True)

    path = os.path.join(OUT, f"g3_joint_ood_e{EPOCHS}_s{SEED}.json")
    json.dump(results, open(path, "w"), indent=2)
    print(f"Saved -> {path}", flush=True)
