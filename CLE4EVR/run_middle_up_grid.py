"""Run the 288-configuration CLE4EVR grid reported in thesis Chapter 5 (CLE4EVR results tables).

Grid: 4 learning rates x 2 batch sizes x 3 epochs-per-stage x 4 training modes x 3 rehearsal modes.
Each run is logged to Weights & Biases under the project CLE4EVR_MiddleUp_new_metrics; with
WANDB_MODE=offline the runs are written to ./wandb/ only, which is what
cle4evr_significance_object_only.py reads.

Usage (from CLE4EVR/, after unzipping clevr_rcnn_pretrained.zip here):
    python run_middle_up_grid.py            # wall-clock seed, as in the thesis runs
    python run_middle_up_grid.py 1234       # fixed seed for every run
"""
import sys
import time

import CLE4EVR_CR_trainer_middle_up

LEARNING_RATES = [1e-3, 1e-4, 3e-4, 3e-5]
BATCH_SIZES = [64, 128]
EPOCHS_PER_STAGE = [20, 50, 100]
MODES = ["baseline", "naive", "two_per_stage", "one_per_stage"]
RECALL_MODES = ["uniform", "linear", "exponential"]


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(time.time())
    print("seed", seed)
    for lr in LEARNING_RATES:
        for bs in BATCH_SIZES:
            for ep in EPOCHS_PER_STAGE:
                for mode in MODES:
                    for recall_mode in RECALL_MODES:
                        config = {
                            "image_size": 28,
                            "seed": seed,
                            "learning_rate": lr,
                            "epochs_per_stage": ep,
                            "batch_size": bs,
                            "datapath": "clevr_rcnn_pretrained",
                            "mode": mode,
                            "wandb_logging": True,
                            "wandb_project": "CLE4EVR_MiddleUp_new_metrics",
                            "recall_mode": recall_mode,
                            "early_stopping": False,
                        }
                        print(config)
                        trainer = CLE4EVR_CR_trainer_middle_up.CLE4EVR_CR_trainer_middle_up(config)
                        trainer.train_all()


if __name__ == "__main__":
    main()
