# Continual Reasoning: thesis code

Code for the PhD thesis *Continual Reasoning* by Sofoklis Kyriakopoulos. Continual Reasoning trains a
Logic Tensor Network (LTN) on a first-order knowledge base in stages: the axioms are split into a
curriculum, and the axioms of earlier stages are replayed (rehearsed) while later ones are learned.

This repository holds only what is needed to regenerate the results reported in the thesis. Each
folder is independent and is run from inside itself, except HELIX, which is run from the repository
root.

| Thesis section | Folder | Task |
|---|---|---|
| Ch. 4, Smokers and Friends | `Smoker_Friends/` | statistical relational reasoning |
| Ch. 4, Penguin Exception Task | `Penguin_Exception_Task/` | rules with exceptions (non-monotonic reasoning) |
| Ch. 5, bAbI Task 1 | `bAbI_dataset/Task1/` | tracking where people are in a story |
| Ch. 5, bAbI Task 2 | `bAbI_dataset/Task2/` | tracking where objects are via who carries them |
| Ch. 5, CLE4EVR | `CLE4EVR/` | visual relational reasoning on CLEVR objects |
| Ch. 6, HELIX | `HELIX/` | visual Sudoku puzzle classification (ViSudo-PC) |
| Ch. 7, operator comparison figures | `LTN_operators/` | product AND against the p-mean-error aggregator |

## Setup

Python 3.10.

```bash
pip install -r requirements.txt
```

Runs log to Weights & Biases. To keep everything local, set `WANDB_MODE=offline` (or `wandb offline`);
several scripts also take `--no-wandb`. On Windows, set `PYTHONIOENCODING=utf-8` so console output with
non-ASCII characters does not fail.

Training is stochastic and several original runs used wall-clock seeds, so re-runs reproduce the
reported means and trends rather than every digit. Where the thesis reports a multi-seed result, the
script below fixes the seeds it used.

## Chapter 4: Smokers and Friends

```bash
cd Smoker_Friends
python sf_sweep.py --seeds 20 --no-wandb   # baseline, task separation, knowledge completion; 20 seeds
python analyze_sf_sweep.py                 # per-stage mean ± SD tables -> sf_sweep_summary.md
```

The heatmap figures come from the three notebooks (`Smoker_Friends_Baseline`, `_Task_Separation`, and
`_Knowledge_Completion`), which log them to W&B.

## Chapter 4: Penguin Exception Task

The stage-by-stage results and figures come from four notebooks, one per curriculum:
`PET_Baseline.ipynb`, `PET_Random.ipynb`, `PET_Task_Seperation_v2.ipynb`, and
`PET_Knowledge_Completion_v2.ipynb`. The 21-seed knowledge-completion result comes from

```bash
cd Penguin_Exception_Task
python pet_kc_sweep.py --seeds 21 --no-wandb
```

## Chapter 5: bAbI Task 1

The parsed stories in `Data/` were produced once from the bAbI `qa1` files with a language model and
are committed as they were used; there is no need to re-parse.

```bash
cd bAbI_dataset/Task1
python run_task1_grid.py --formulation unary     # curriculum and hyperparameter sweep (see --help)
python run_task1_grid.py --formulation binary
python g1_heldout_reeval.py                      # best configuration on the held-out test split
python g4_gradient_conflict.py --formulation unary  --recall exponential --stories 20
python g4_gradient_conflict.py --formulation binary --recall exponential --stories 20
python optimizer_reset_check.py                  # footnote: resetting Adam between stages
```

`bAbI_qa1_unaryPredicates_bestmodel.ipynb` trains the best configuration, and `Test_single_story.ipynb`
produces the single-story belief trajectories (logged to W&B).

## Chapter 5: bAbI Task 2

```bash
cd bAbI_dataset/Task2
python run_full_grid.py --workers 4    # 36 conditions x 5 seeds (results table)
python run_robustness.py --workers 4   # 200 and 500 epochs per stage, 5 seeds
```

`bAbI_CR_trainer_task2_softmax.py` is the first formulation (sigmoid carrying) and
`bAbI_CR_trainer_task2_softmax_v2.py` the second (softmax carrying); the grid runs both.

## Chapter 5: CLE4EVR

Unzip the pre-extracted object-pair crops first. They are the release of the NeSy-CL benchmark
(github.com/ema-marconato/NeSy-CL) and unpack to `clevr_rcnn_pretrained/` and
`clevr_ood_test_rcnn_pretrained/`.

```bash
cd CLE4EVR
unzip clevr_rcnn_pretrained.zip
WANDB_MODE=offline python run_middle_up_grid.py   # the 288-run grid
python cle4evr_significance_object_only.py         # baseline vs Continual Reasoning tests, reads ./wandb
```

The follow-up analyses in `analyses/` write to `analyses/results/`. Run `ood_diagnostic.py` first, for
seeds 42, 123, and 7: it trains and saves the models that the probe scripts load.

```bash
for s in 42 123 7; do python analyses/ood_diagnostic.py 100 $s; done
```

| Thesis result | Script |
|---|---|
| out-of-distribution accuracy, per-level table | `ood_diagnostic.py <epochs> <seed>` |
| joint training comparison | `g3_joint_ood.py <epochs> <seed>`, then `g3_compare.py` |
| five-seed relational values | `ood_postfix_comparison.py 100 42,123,7,1000,2024` |
| deterministic evaluation parity | `bench_evalmode.py 100 <seed>` |
| replay variants | `replay_diagnosis.py <epochs> <seed> <variants>` |
| axiom-removal check | `cheat_ablation.py <epochs> <seed>` |
| compute-matched comparison | `g5_compute_matched.py <seed>` |
| rehearsal-free collapse trace | `g6_naive_trace.py 100 <seed>` |
| reversed stage order | `g7_stage_order_granularity.py <arm> <seed>` |
| data-staged and connected knowledge bases | `g8_data_staged.py`, `g9_bridged_bottom_up.py`, `g10_anchored.py` |
| shape/colour proxy probe | `proxy_probe.py` |
| shortcut anatomy and greyscale test | `probe_shortcut_anatomy.py`, `probe_greyscale_intervention.py` |
| per-class accuracies under the benchmark's protocol | `marconato_protocol_probe.py` |
| false-positive comparison | `middleup_decode_shift.py 100 <seed>` |

## Chapter 6: HELIX

Run from the repository root. Download the data first (the official 4x4 splits are about 760 MB
zipped, about 10 GB extracted):

```bash
python -m HELIX.data.download sample mnist4          # sample set and official 4x4 MNIST splits
python -m HELIX.data.download fmnist4 transfer4      # only for the transfer experiment
python HELIX/run_ch6.py joint curriculum             # joint-plus-ramp and six-stage curriculum
python HELIX/run_ch6.py transfer                     # MNIST -> FashionMNIST and MNIST 1-4 -> 5-8
python HELIX/run_ch6.py severed frozen collapsed     # mechanism ablations
```

`run_ch6.py --dry-run` prints every command, and `--seeds` and `--splits` select a subset. Each run's
log is written to `runs/<name>.log`; the puzzle accuracy is at the end of the log and in the W&B
summary.

## Chapter 7: operator comparison figures

```bash
cd LTN_operators
python plot_andprod_vs_pmean.py
```

## Results that are not produced by a single script

Some numbers in the thesis were aggregated by hand from the runs above rather than by a script: the
bAbI Task 1 grid tables (from the W&B runs of the sweep), the Penguin Exception Task stage tables, the
HELIX means and standard deviations over seeds and splits (from the run logs), and the CLE4EVR grid
breakdowns by learning rate, epochs, and rehearsal mode. Two CLE4EVR statistics, the nearest-neighbour
pixel baseline and the shape/colour overlap counts, came from one-off scripts that were not kept.
Published baselines from other systems are quoted from their papers.

## License

MIT, see `LICENSE`.
