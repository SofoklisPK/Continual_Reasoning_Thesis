from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class DataPolicy:
    bootstrap_fraction: float = 0.1
    cell_labels_stages: Tuple[int, ...] = (1,)
    puzzle_labels_stages: Tuple[int, ...] = (2, 4, 6)  # Reasoner trains on puzzle label
    full_dataset_stages: Tuple[int, ...] = (2, 3, 4, 5, 6)
    # P5-1b top-down paradigm (see HELIX/docs/research/stage0_topdown_design.md).
    # - "ground_up": Stage 1 uses bootstrap_fraction-of-puzzles (existing behaviour).
    # - "top_down":  Stage 1 uses a stratified per-class cell-level subset; only the
    #   sampled cells contribute to the digit CE loss via a per-cell mask. The rest
    #   of the curriculum is unchanged.
    paradigm: str = "ground_up"  # ground_up | top_down
    # Top-down only: fraction of each digit class's cells to label. With 4 classes
    # and 100 4×4 train puzzles, 0.1 yields ≈40 labeled cells per class.
    stage0_per_class_fraction: float = 0.1


@dataclass
class HELIXConfig:
    # Data
    data_dir: str = "HELIX/data/visudo_4x4_mnist"
    # When non-empty, ViSudo files are resolved under ``Path(data_dir) / visudo_relative_root``
    # (pin a ViSudo-PC ``split__NN`` tree without moving the repo default data_dir).
    visudo_relative_root: str = ""
    # When non-empty and multiple ``train_puzzle_pixels.txt`` matches exist under the search
    # root, keep only roots whose path contains this substring (e.g. ``split__05``).
    visudo_split_path_must_contain: str = ""
    puzzle_size: int = 4
    num_digits: int = 4
    data_policy: DataPolicy = field(default_factory=DataPolicy)

    # Grounder
    # symbol_4: standard ``DigitNN`` with ``num_digits`` outputs (Sudoku symbols).
    # mnist10_4: 10 MNIST logits + ``Linear(10, num_digits)`` to symbol logits (reasoner stays 4-way).
    digit_head_mode: str = "symbol_4"  # symbol_4 | mnist10_4
    digit_mnist_symbol_proj_learnable: bool = True
    digit_network_arch: str = "lenet"  # one of: default, lenet
    digit_hidden_sizes: Tuple[int, ...] = (256, 128)
    shortcut_hidden_sizes: Tuple[int, ...] = (512, 256)
    # Shortcut head architecture for valid_row/valid_col/valid_box.
    # - mlp: original flat MLP over concatenated group patch.
    # - rrn_full: RRN-style message passing with full adjacency within the group.
    # - rrn_self: RRN-style backbone but self-only adjacency (ablates relational message passing).
    shortcut_head_arch: str = "mlp"  # mlp | rrn_full | rrn_self | lenet_cnn
    puzzle_head_arch: str = "rrn"  # one of: cnn, rrn, vspc_cnn, lenet_cnn
    puzzle_rrn_hidden_size: int = 128
    puzzle_rrn_steps: int = 8
    # When True, pMean aggregation uses LTNtorch ``AggregPMean`` (import ``ltn``).
    grounder_use_ltntorch: bool = False

    # Reasoner
    reasoner_lr: float = 1e-3
    bidir_max_iterations: int = 10
    bidir_convergence_eps: float = 1e-4
    # P5-4 ablation: when True, every interval bound [lo, hi] is collapsed to its
    # midpoint after every gate iteration (lo = hi = (lo+hi)/2). Reduces the
    # interval-valued Łukasiewicz logic to point-estimate Łukasiewicz logic.
    reasoner_force_collapse_bounds: bool = False
    # When True, GroupValidityGate downward output is merged back into cell bounds
    # so later bidirectional iterations see tightened inputs (Direction 1).
    reasoner_apply_cell_downward: bool = True
    puzzle_interval_width_penalty: float = 0.25
    puzzle_decision_threshold: float = 0.5
    # Structural puzzle node: how fused row/col/box intervals are aggregated.
    # "mean": arity-normalized Łukasiewicz AND → upward = arithmetic mean (legacy, compensative).
    # "product": product t-norm on 12 bounds (strict AND; one low group drives puzzle toward 0).
    puzzle_aggregate: str = "product"  # mean | product (grounder-focused default B)
    # OR over cells in ExistsDigitGate (digit present somewhere in group).
    # "probabilistic": product t-conorm 1 - ∏(1-x); algebraic dual to product AND (see IV note).
    # "luk": Łukasiewicz OR (default) — gentler on soft digit posteriors than probabilistic OR.
    cell_or: str = "probabilistic"  # probabilistic | luk (pairs with product aggregate for grounder)
    # When True, Reasoner **training** in Stages 4 and 6 uses ``shortcut_bounds=None``
    # and ``puzzle_shortcut_bounds=None`` (same structural fusion as Stage 2). Eval
    # and Grounder shortcut stages still use learned shortcuts where applicable.
    reasoner_training_neutral_shortcuts: bool = False

    # Stage 5 teacher for valid_puzzle (Direction 2). Must stay acyclic (contract §3).
    # digits_only | structural_with_group_shortcuts | full_coupled | ground_truth_puzzle_label
    # ground_truth_puzzle_label: T1b diagnostic — BCE against GT labels, bypasses Reasoner teacher.
    # Default B (operator-gap / grounder puzzle): digits_only teacher + mean Stage-5 scalar.
    stage5_teacher: str = "digits_only"

    # Stage 5 grounder puzzle shortcut training ablations.
    # "Aggregate" selects how multiple Stage-5 loss terms are reduced to a scalar.
    # "Terms" selects which sub-loss terms are included for Grounder student training.
    stage5_loss_aggregate: str = "mean"  # pmean | mean | max
    stage5_loss_terms: str = "full"  # full | puzzle_only

    # Reasoner training control for structural-vs-shortcut balance ablations.
    # - stage2_reasoner_train: if False, Stage 2 does structural inference only (no optimizer steps).
    # - stage4/6_reasoner_loss_mode:
    #     * puzzle_label: original supervised reasoner training on puzzle_label
    #     * distill_from_grounder: train reasoner so its fused group/puzzle bounds match grounder shortcut evidence
    stage2_reasoner_train: bool = True
    stage4_reasoner_loss_mode: str = "puzzle_label"  # puzzle_label | distill_from_grounder
    stage6_reasoner_loss_mode: str = "puzzle_label"  # puzzle_label | distill_from_grounder

    # Shortcut coupling strength in Stages 4 & 6 (Direction 3). 1 = full coupling.
    # linear_ramp / cosine ramp from 0→1 over first coupling_ramp_epoch_fraction of each stage.
    coupling_schedule: str = "linear_ramp"  # constant | linear_ramp | cosine
    coupling_ramp_epoch_fraction: float = 0.25

    # Confidence gating: blend shortcut q toward neutral 1 when digit confidence is low (Direction 5).
    coupling_confidence_gating: bool = False
    coupling_gate_min: float = 0.5
    coupling_gate_sharpness: float = 5.0  # maps mean max prob to gate in [gate_min, 1]

    # Post-hoc digit calibration at eval (Direction 4). None = disabled. Can load from JSON.
    digit_temperature: float | None = None
    digit_temperature_json: str = ""

    # Optional checkpoint for robust_eval / resume (Direction 7).
    checkpoint_save_path: str = ""
    # When True, log the HELIX Health metrics (SCS / TAR / ICRE / HHS) at the
    # end of every stage's eval. See helix_health_metrics.md. Adds ~5% wallclock
    # per stage due to two extra Reasoner forward passes per eval.
    log_helix_health: bool = False
    # Default since 2026-05-23. Train the grounder shortcut heads directly
    # against the midpoint of the Reasoner teacher bounds (target = (lo+hi)/2
    # instead of 1 - dual_loss(lo, hi)). At forward time, feed the shortcut's
    # raw p as q = p (no dual-loss inversion). This removes the [1/3, 1] target
    # compression that motivated the legacy p -> q transform and lets the
    # grounder's bound have equal AND-authority with the structural Reasoner
    # bound. A1-direct beat A1 baseline by +0.07 reasoner / +0.085 grounder on
    # sample_4x4 seed 0; see shortcut_direct_target_ablation.md.
    # Set False (or pass --no-shortcut-direct-target) to restore the legacy
    # dual-loss compression + inversion path for back-compat with pre-2026-05-23
    # runs.
    shortcut_direct_target: bool = True
    # P5-2 transfer learning: load a pre-trained checkpoint at trainer construction.
    # When non-empty, the trainer loads grounder + reasoner state_dicts after
    # initialisation. Pair with --transfer-stage1-only and the freeze flags below
    # to retrain DigitNN on a new image domain while keeping higher-level networks
    # frozen. The loaded checkpoint must have matching architecture.
    checkpoint_load_path: str = ""
    # P5-2 transfer learning: when True, after Stage 1 the curriculum stops.
    # Used to retrain only the digit perception on a new domain after loading a
    # pretrained checkpoint. With the freeze_* flags below, this gives a clean
    # "only DigitNN moves" transfer protocol.
    transfer_stage1_only: bool = False
    # P5-2 transfer learning: per-component freezes. When True, the corresponding
    # parameters are excluded from every optimiser the trainer constructs.
    freeze_shortcut_heads: bool = False
    freeze_puzzle_head: bool = False
    freeze_reasoner_gates: bool = False

    # Training
    learning_rate: float = 1e-3
    batch_size: int = 32
    max_epochs_per_stage: int = 30
    # P5-0 ablation: when set to "joint", the 6-stage curriculum is replaced by a
    # single end-to-end loop. The perceptual bootstrap (Stage 1 / Stage 0) still runs
    # once at the start to anchor digit perception, then all grounder + reasoner
    # parameters train jointly under L_digit + L_reasoner_puzzle_BCE.
    curriculum_mode: str = "staged"  # staged | joint
    # Total epoch budget for the joint loop (must cover the equivalent of all 6 stages).
    max_epochs_joint: int = 200
    # When True, the joint loop ramps shortcut coupling 0 → 1 over the first
    # ``coupling_ramp_epoch_fraction`` of ``max_epochs_joint``. Matches the
    # protection that staged Stage 4 / Stage 6 receive via coupling_schedule.
    # Use to disentangle "staging" from "gradual shortcut coupling" in the
    # P5-0 A2 ablation (A2-naive vs A2-ramped).
    joint_apply_coupling_ramp: bool = False
    # When True, the joint loop adds a Stage-5-equivalent distillation term:
    # `compute_stage5_loss_shared(grid_img, labels, digits_only_reasoner_bounds)`.
    # This is what trains the grounder shortcut and puzzle networks in the staged
    # curriculum; without it, joint mode leaves grounder_puzzle at random (0.5).
    # Used in the A2-distill variant of P5-0 to test whether joint training can
    # match the staged curriculum on the grounder_puzzle metric.
    joint_apply_grounder_distill: bool = False
    # R-1 (gap_closure_audit_20260526): when True, after the joint training loop
    # converges, run a Stage-5-equivalent follow-up phase that freezes the Reasoner
    # and trains the grounder shortcut + puzzle heads against detached digits_only
    # Reasoner bounds. This replicates the staged curriculum's freeze-and-focus
    # mechanism without using the curriculum. Tests whether the curriculum's
    # grounder lift is mechanistically about the Stage 5 pattern, not the staging.
    joint_followup_stage5: bool = False
    # When True (and joint_followup_stage5 is also True), additionally run a
    # Stage-6-equivalent phase after the Stage 5 follow-up. This unfreezes the
    # Reasoner and re-trains it against the puzzle label with the now-trained
    # shortcuts. Recovers reasoner_puzzle accuracy that drifts during the Stage 5
    # phase when the digit head also trains.
    joint_followup_stage6: bool = False
    convergence_window: int = 5
    convergence_threshold: float = -1.0  # disable early-stop via convergence check (B / recovery runs)
    # Patience-based convergence: each stage stops when its primary eval metric
    # (digit_acc / reasoner_puzzle_acc / grounder_group_acc / grounder_puzzle_acc)
    # has not improved by > convergence_eval_delta for this many consecutive epochs,
    # then restores the best checkpoint from that stage.
    # 0 = disabled (use loss-plateau detection via convergence_threshold / window).
    convergence_patience: int = 0
    convergence_eval_delta: float = 0.005
    # Minimum epochs each stage must train before patience can trigger.
    # Prevents premature exit in stages whose primary metric initially drops
    # before recovering (e.g. Stage 4: Reasoner accuracy dips when shortcut
    # coupling is first introduced, then recovers over ~20 epochs).
    convergence_patience_min_epochs: int = 0
    num_cycles: int = 1

    # Loss (fixed for Phase 1)
    alpha: float = 1.0
    beta: float = 0.5
    pmean_p: float = 2.0

    # Gradient clipping. 0 = disabled; recommended 1.0 for shared-backbone runs.
    grad_clip: float = 0.0

    # Monitoring
    use_wandb: bool = True
    project_name: str = "helix-investigation"
    run_name: str = ""
    # When non-empty, writes per-epoch JSONL + manifest + summary under a new timestamped subdir.
    benchmark_log_dir: str = ""
    # With benchmark_log_dir: cap in-memory ``Tracker.history`` per metric (RAM). 0 = auto
    # ``max(2 * convergence_window + 5, 64)``; -1 = unlimited (can use huge RAM).
    benchmark_max_history_per_key: int = 0
    # If True, embed ``history`` in summary.json; default False (use metrics.jsonl for curves).
    benchmark_include_history_in_summary: bool = False

    # Interval width alarms (Stage 2 eval cadence). Off by default; thresholds from corpus fit.
    width_alarm_enabled: bool = False
    width_alarm_threshold: float | None = None  # fire if effective width > this after Stage 2 eval
    width_spike_abs_delta: float | None = None  # fire if |w_t - w_{t-1}| > this (consecutive evals)
    width_alarm_patience_evals: int = 1  # consecutive evals with a breach before firing
    width_early_stop_stage2: bool = False  # break Stage 2 epoch loop when alarm fires
    width_alarm_config_path: str = ""  # optional JSON with width_alarm_threshold / width_spike_abs_delta

    # Post-training puzzle diagnostics: extra test passes writing per-sample JSONL + summaries
    # under ``<puzzle_experiment_dir>/<UTC timestamp>/`` (streaming; bounded RAM).
    puzzle_experiment_dir: str = ""

    # Experiment 1: lenet-width hierarchy.
    # Set shortcut_head_arch="lenet_cnn" and puzzle_head_arch="lenet_cnn" to activate.

    # Experiment 2: shared full-grid backbone.
    # "" = disabled (independent networks); "full_grid_a" = standard CNN + AdaptiveAvgPool;
    # "full_grid_b" = patch-embed stride-28 conv (exact cell-boundary alignment).
    grounder_shared_backbone: str = ""
    shared_backbone_channels: int = 256  # feature map depth from backbone
    # ViT backbone (P5-5). Used when grounder_shared_backbone == "vit".
    vit_num_blocks: int = 4
    vit_embed_dim: int = 128
    vit_num_heads: int = 4
    vit_mlp_ratio: float = 2.0
    # "pre" reads digit head from patch-embed tokens (Arm A-pre / Arm C).
    # "post" reads digit head from cell tokens after L transformer blocks (Arm A-post).
    vit_digit_head_position: str = "pre"
    # When True, bypass Reasoner+curriculum entirely and train a ViT puzzle
    # classifier directly with BCE on the puzzle label (Arm A-Baseline).
    baseline_vit_only: bool = False
    baseline_vit_epochs: int = 200
    baseline_vit_lr: float = 1e-3
    baseline_vit_patience: int = 20
    # ViT v2 hyperparameters (P5-5 v2 redesign).
    vit_attn_dropout: float = 0.0
    vit_mlp_dropout: float = 0.0
    vit_drop_path: float = 0.0
    vit_use_adamw: bool = False
    vit_weight_decay: float = 0.05
    vit_beta1: float = 0.9
    vit_beta2: float = 0.95
    vit_warmup_frac: float = 0.0   # fraction of total epochs for linear warmup
    vit_cosine_schedule: bool = False  # cosine decay after warmup
    # Augmentation: validity-preserving permutations on train split only.
    augment_train: bool = False
    augment_relabel_digits: bool = False  # only safe for baseline_vit_only
    augment_prob: float = 1.0

    # P5-5 v4: ViT-style optimiser recipe applied to the *curriculum* stages
    # (Stages 1-6 in HELIXTrainer), not just the baseline ViT-only arm.
    curriculum_use_adamw: bool = False
    curriculum_weight_decay: float = 0.05
    curriculum_beta1: float = 0.9
    curriculum_beta2: float = 0.95
    # Per-stage warmup fraction and cosine decay (applied within each stage's
    # max_epochs_per_stage budget). 0.0 / False = flat LR (legacy).
    curriculum_warmup_frac: float = 0.0
    curriculum_cosine_schedule: bool = False
    # Optional per-stage LR overrides for the long-tail stages (None = use
    # config.learning_rate for grounder stages, config.reasoner_lr for reasoner stages).
    stage5_lr_override: float | None = None
    stage6_lr_override: float | None = None

    # T1a: skip Stage 5 entirely (valid_puzzle NN is never added; Stage 6 runs with group shortcuts only).
    skip_stage5: bool = False

    # Optional global seed (torch / numpy / random). None = do not change RNG state.
    seed: int | None = None

    # Device
    device: str = "cuda"
