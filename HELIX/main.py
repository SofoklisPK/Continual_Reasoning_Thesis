"""HELIX Phase 1 entry point (6-stage loop:
digits → Reasoner → shortcuts → coupled Reasoner → puzzle NN → final coupled Reasoner).

Usage:
    python -m HELIX.main [options]

Examples:
    python -m HELIX.main
    python -m HELIX.main --no-wandb --max-epochs 50
    python -m HELIX.main --lr 0.0005 --batch-size 32 --num-cycles 2
"""

import argparse
import random
import sys

import numpy as np
import torch

from HELIX.config import DataPolicy, HELIXConfig
from HELIX.trainer.helix_trainer import HELIXTrainer


def parse_args() -> HELIXConfig:
    parser = argparse.ArgumentParser(description="HELIX Phase 1: 4x4 MNIST-Sudoku")

    parser.add_argument("--data-dir", type=str, default="HELIX/data/visudo_4x4_mnist")
    parser.add_argument(
        "--visudo-relative-root",
        type=str,
        default="",
        help=(
            "Subpath under --data-dir where ViSudo split files live "
            "(e.g. path/to/split__05). See HELIX.data.dataset.resolve_visudo_data_dir."
        ),
    )
    parser.add_argument(
        "--visudo-split-path-must-contain",
        type=str,
        default="",
        help=(
            "If multiple ViSudo roots match under the search tree, require this substring "
            "in the resolved path (e.g. split__07)."
        ),
    )
    parser.add_argument(
        "--digit-head-mode",
        type=str,
        default="symbol_4",
        choices=("symbol_4", "mnist10_4"),
        help="symbol_4=4-way Sudoku head; mnist10_4=10 MNIST logits + linear map to 4 symbols.",
    )
    parser.add_argument(
        "--digit-mnist-symbol-proj-frozen",
        action="store_true",
        help="With mnist10_4, freeze the 10→num_digits projection (default: learnable).",
    )
    parser.add_argument("--puzzle-size", type=int, default=4)
    # Default to None so we can auto-couple num_digits = puzzle_size when the
    # user did not pass --num-digits explicitly. n×n ViSudo always has n symbols.
    parser.add_argument("--num-digits", type=int, default=None)
    parser.add_argument(
        "--digit-network-arch",
        type=str,
        default="lenet",
        choices=("default", "lenet"),
        help="Digit predicate architecture. 'lenet' uses conv5/pool2/conv5/pool2 and 320->50->C.",
    )

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--reasoner-lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--convergence-window", type=int, default=5)
    parser.add_argument(
        "--convergence-threshold",
        type=float,
        default=-1.0,
        help="Train loss plateau threshold; -1 disables early stopping on this check (recovery/B preset).",
    )
    parser.add_argument(
        "--convergence-patience",
        type=int,
        default=0,
        help=(
            "Patience-based convergence: stop each stage when its primary eval metric "
            "(digit_acc / reasoner_puzzle_acc / grounder_group_acc / grounder_puzzle_acc) "
            "has not improved by > --convergence-eval-delta for this many consecutive epochs, "
            "then restore the best checkpoint from that stage. "
            "0 = disabled (use loss-plateau detection). "
            "Recommended starting value: 8-15."
        ),
    )
    parser.add_argument(
        "--convergence-eval-delta",
        type=float,
        default=0.005,
        help="Minimum improvement required to reset the patience counter (default 0.005 = 0.5%%).",
    )
    parser.add_argument(
        "--convergence-patience-min-epochs",
        type=int,
        default=0,
        help=(
            "Minimum epochs each stage must train before patience can stop it. "
            "Use ~20 when stages have an initial metric dip before recovery "
            "(e.g. Stage 4 with shortcut coupling). 0 = no warmup."
        ),
    )
    parser.add_argument("--num-cycles", type=int, default=1)

    parser.add_argument("--bidir-max-iter", type=int, default=10)
    parser.add_argument("--bidir-eps", type=float, default=1e-4)
    parser.add_argument("--puzzle-width-penalty", type=float, default=0.25)
    parser.add_argument("--puzzle-threshold", type=float, default=0.5)
    parser.add_argument(
        "--puzzle-aggregate",
        type=str,
        default="product",
        choices=("mean", "product"),
        help="Structural puzzle: mean=normalized Łuk (avg); product=product t-norm (strict AND).",
    )
    parser.add_argument(
        "--cell-or",
        type=str,
        default="probabilistic",
        choices=("probabilistic", "luk"),
        help="Cell OR: probabilistic=1-prod(1-x) (product dual); luk=Łuk OR (softer for fuzzy digits).",
    )

    parser.add_argument(
        "--no-reasoner-cell-downward",
        action="store_true",
        help="Disable merging GroupValidityGate downward bounds into cell inputs (Dir1 baseline).",
    )
    parser.add_argument(
        "--reasoner-force-collapse-bounds",
        action="store_true",
        help=(
            "P5-4 ablation: collapse every Reasoner interval [lo, hi] to its midpoint "
            "after each bidir iteration, reducing interval-valued Łukasiewicz logic to "
            "point-estimate Łukasiewicz logic. Used to test whether explicit uncertainty "
            "bounds add measurable value over point estimates."
        ),
    )
    parser.add_argument(
        "--curriculum-mode",
        type=str,
        default="staged",
        choices=("staged", "joint"),
        help=(
            "P5-0 ablation. 'staged' (default) runs the 6-stage curriculum. 'joint' "
            "replaces the 6 stages with a single end-to-end loop after the perceptual "
            "bootstrap; all Grounder + Reasoner parameters train together under "
            "L_digit + L_reasoner_puzzle_BCE."
        ),
    )
    parser.add_argument(
        "--max-epochs-joint",
        type=int,
        default=200,
        help="Epoch cap for the joint training loop (only used when --curriculum-mode=joint).",
    )
    parser.add_argument(
        "--joint-apply-coupling-ramp",
        action="store_true",
        help=(
            "Joint mode: ramp shortcut coupling 0 → 1 over the first "
            "coupling_ramp_epoch_fraction of max_epochs_joint. Matches the staged "
            "Stage 4 / Stage 6 protection. Used for the A2-ramped variant of P5-0."
        ),
    )
    parser.add_argument(
        "--joint-apply-grounder-distill",
        action="store_true",
        help=(
            "Joint mode: add a Stage-5-equivalent grounder distillation term so "
            "shortcut + puzzle heads receive a teacher signal. Required to get "
            "grounder_puzzle off 0.5 in joint training (A2-distill variant of P5-0)."
        ),
    )
    parser.add_argument(
        "--joint-followup-stage6",
        action="store_true",
        help=(
            "Pair with --joint-followup-stage5: also run a Stage-6-equivalent "
            "Reasoner-recovery phase after the Stage 5 follow-up, to repair the "
            "Reasoner drift caused by digit head training during Stage 5."
        ),
    )
    parser.add_argument(
        "--joint-followup-stage5",
        action="store_true",
        help=(
            "After the joint loop converges, run a Stage-5-equivalent follow-up "
            "phase that freezes the Reasoner and trains the grounder shortcut + "
            "puzzle heads against detached digits_only Reasoner bounds. Tests "
            "whether the curriculum's grounder lift is the freeze-and-focus "
            "mechanism rather than the staging. See gap_closure_audit_20260526.md."
        ),
    )
    parser.add_argument(
        "--log-helix-health",
        action="store_true",
        help=(
            "Log SCS / TAR / ICRE / HHS at every stage exit. Adds ~5%% wallclock "
            "per stage (two extra Reasoner forward passes per eval). See "
            "HELIX/docs/research/helix_health_metrics.md."
        ),
    )
    parser.add_argument(
        "--shortcut-direct-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "DEFAULT TRUE since 2026-05-23. Train grounder shortcut heads "
            "against (lo+hi)/2 instead of 1 - dual_loss(lo,hi); feed shortcut "
            "output as q = p (no inversion). Use --no-shortcut-direct-target "
            "to restore the legacy dual-loss compression + inversion. See "
            "HELIX/docs/research/shortcut_direct_target_ablation.md."
        ),
    )
    parser.add_argument(
        "--paradigm",
        type=str,
        default="ground_up",
        choices=("ground_up", "top_down"),
        help=(
            "Supervision paradigm. 'ground_up' (default) uses bootstrap_fraction-of-puzzles "
            "for Stage 1 (current behaviour). 'top_down' replaces Stage 1 with a stratified "
            "per-class cell-level anchor (Stage 0); only the sampled cells contribute to the "
            "digit CE loss. See stage0_topdown_design.md."
        ),
    )
    parser.add_argument(
        "--stage0-per-class-fraction",
        type=float,
        default=0.1,
        help="Top-down paradigm: fraction of each digit class's cells to label (default 0.1).",
    )
    # P5-2 transfer learning flags
    parser.add_argument(
        "--checkpoint-load-path",
        type=str,
        default="",
        help="P5-2: pretrained checkpoint to load (grounder+reasoner state_dicts).",
    )
    parser.add_argument(
        "--transfer-stage1-only",
        action="store_true",
        help="P5-2: run only Stage 1 / Stage 0 then stop. Used after --checkpoint-load-path "
             "to retrain DigitNN on a new image domain while keeping higher-level networks frozen.",
    )
    parser.add_argument(
        "--freeze-shortcut-heads",
        action="store_true",
        help="P5-2: freeze valid_row/col/box shortcut heads (or shared group_heads).",
    )
    parser.add_argument(
        "--freeze-puzzle-head",
        action="store_true",
        help="P5-2: freeze valid_puzzle head (or shared puzzle_head + pos_embed).",
    )
    parser.add_argument(
        "--freeze-reasoner-gates",
        action="store_true",
        help="P5-2: freeze all Reasoner parameters. Pair with --checkpoint-load-path for "
             "transfer-learning ablations.",
    )
    parser.add_argument(
        "--stage5-teacher",
        type=str,
        default="digits_only",
        choices=(
            "digits_only",
            "structural_with_group_shortcuts",
            "full_coupled",
            "ground_truth_puzzle_label",
        ),
        help="Stage 5 teacher for valid_puzzle. 'ground_truth_puzzle_label' uses BCE against GT labels (T1b diagnostic).",
    )

    parser.add_argument(
        "--stage5-loss-aggregate",
        type=str,
        default="mean",
        choices=("pmean", "mean", "max"),
        help="Stage 5 grounder loss reduction strategy across term losses.",
    )
    parser.add_argument(
        "--stage5-loss-terms",
        type=str,
        default="full",
        choices=("full", "puzzle_only"),
        help="Stage 5 grounder included loss terms for valid_puzzle training.",
    )
    parser.add_argument(
        "--coupling-schedule",
        type=str,
        default="linear_ramp",
        choices=("constant", "linear_ramp", "cosine"),
        help="Shortcut coupling strength schedule in Stages 4 and 6 (Direction 3).",
    )
    parser.add_argument(
        "--coupling-ramp-epoch-fraction",
        type=float,
        default=0.25,
        help="Fraction of max_epochs_per_stage for 0→1 ramp (linear_ramp / cosine).",
    )
    parser.add_argument(
        "--coupling-confidence-gating",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Scale shortcut q toward neutral when digit confidence is low (Direction 5).",
    )
    parser.add_argument(
        "--coupling-gate-min",
        type=float,
        default=0.5,
        help="Minimum coupling gate (high confidence → 1.0).",
    )
    parser.add_argument(
        "--coupling-gate-sharpness",
        type=float,
        default=5.0,
        help="Sigmoid sharpness mapping mean max digit prob to gate.",
    )
    parser.add_argument(
        "--digit-temperature",
        type=float,
        default=None,
        help="Optional temperature for digit softmax at eval (Direction 4).",
    )
    parser.add_argument(
        "--digit-temperature-json",
        type=str,
        default="",
        help="JSON file with {\"temperature\": T} from fit_digit_temperature.py.",
    )
    parser.add_argument(
        "--checkpoint-save-path",
        type=str,
        default="",
        help="If set, save grounder+reasoner state and config here after training (Dir7).",
    )

    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--pmean-p", type=float, default=2.0)

    parser.add_argument("--bootstrap-fraction", type=float, default=0.1)
    parser.add_argument(
        "--puzzle-head-arch",
        type=str,
        default="rrn",
        choices=("cnn", "rrn", "vspc_cnn", "lenet_cnn"),
        help="Architecture for valid_puzzle shortcut network.",
    )
    parser.add_argument(
        "--shortcut-head-arch",
        type=str,
        default="mlp",
        choices=("mlp", "rrn_full", "rrn_self", "lenet_cnn"),
        help="Architecture for valid_row/valid_col/valid_box shortcut networks.",
    )
    parser.add_argument(
        "--puzzle-rrn-hidden-size",
        type=int,
        default=128,
        help="Hidden size for RRN puzzle head (if --puzzle-head-arch=rrn).",
    )
    parser.add_argument(
        "--puzzle-rrn-steps",
        type=int,
        default=8,
        help="Message-passing steps for RRN puzzle head (if --puzzle-head-arch=rrn).",
    )

    parser.add_argument(
        "--grounder-use-ltntorch",
        action="store_true",
        help="Use LTNtorch AggregPMean for Grounder pMean aggregation (Phase A).",
    )

    parser.add_argument(
        "--no-stage2-reasoner-train",
        action="store_true",
        help="Skip Stage 2 reasoner optimizer steps; use structural inference only.",
    )
    parser.add_argument(
        "--reasoner-training-neutral-shortcuts",
        action="store_true",
        help=(
            "Stages 4 and 6: train Reasoner with neutral shortcut bounds (structural fusion only), "
            "like Stage 2; does not apply to distill_from_grounder modes."
        ),
    )
    parser.add_argument(
        "--stage4-reasoner-loss-mode",
        type=str,
        default="puzzle_label",
        choices=("puzzle_label", "distill_from_grounder"),
        help=(
            "Stage 4 reasoner loss mode. "
            "'distill_from_grounder' trains fused bounds to match grounder shortcut evidence "
            "without using puzzle_label supervision."
        ),
    )
    parser.add_argument(
        "--stage6-reasoner-loss-mode",
        type=str,
        default="puzzle_label",
        choices=("puzzle_label", "distill_from_grounder"),
        help=(
            "Stage 6 reasoner loss mode. "
            "'distill_from_grounder' trains fused bounds to match grounder shortcut evidence "
            "without using puzzle_label supervision."
        ),
    )

    parser.add_argument(
        "--benchmark-log-dir",
        type=str,
        default="",
        help=(
            "Directory for benchmark artifacts: timestamped subdir with metrics.jsonl, "
            "manifest.json, summary.json (for comparing runs)."
        ),
    )
    parser.add_argument(
        "--benchmark-max-history-per-key",
        type=int,
        default=0,
        help=(
            "Cap Tracker history list length per metric when --benchmark-log-dir is set "
            "(saves RAM). 0=auto max(2*convergence_window+5, 64). -1=unlimited."
        ),
    )
    parser.add_argument(
        "--benchmark-full-summary-history",
        action="store_true",
        help="Embed in-memory history in summary.json (large); default is metrics.jsonl only.",
    )

    parser.add_argument(
        "--puzzle-experiment-dir",
        type=str,
        default="",
        help=(
            "After training, run extra test passes (full / neutral / group-only / puzzle-only / "
            "oracle digits) and stream per-puzzle rows to JSONL + summaries under a UTC subdir."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed (random, numpy, torch, and CUDA if available).",
    )

    parser.add_argument(
        "--grounder-shared-backbone",
        type=str,
        default="",
        choices=("", "full_grid_a", "full_grid_b", "vit"),
        help=(
            "Experiment 2: shared full-grid backbone for all Grounder predicates. "
            "full_grid_a=standard CNN+AdaptiveAvgPool; full_grid_b=patch-embed stride-28; "
            "vit=patch-embed + L pre-norm transformer blocks (P5-5 ablation)."
        ),
    )
    parser.add_argument(
        "--shared-backbone-channels",
        type=int,
        default=256,
        help="Feature map depth from the shared backbone (Experiment 2).",
    )
    # P5-5: ViT-specific knobs.
    parser.add_argument("--vit-num-blocks", type=int, default=4,
                        help="Number of transformer blocks in the ViT backbone. 0 = Arm C (HELIX-Minimal).")
    parser.add_argument("--vit-embed-dim", type=int, default=128,
                        help="ViT token embedding dimension. Must be divisible by 4.")
    parser.add_argument("--vit-num-heads", type=int, default=4,
                        help="ViT attention heads per block.")
    parser.add_argument("--vit-mlp-ratio", type=float, default=2.0,
                        help="ViT MLP hidden ratio.")
    parser.add_argument("--vit-digit-head-position", type=str, default="pre",
                        choices=("pre", "post"),
                        help="Read ViT digit head from pre-attention patch tokens (default) or post-attention cell tokens.")
    parser.add_argument("--baseline-vit-only", action="store_true",
                        help="P5-5 Arm A-Baseline: bypass Reasoner+curriculum, train ViT puzzle classifier directly with BCE.")
    parser.add_argument("--baseline-vit-epochs", type=int, default=200)
    parser.add_argument("--baseline-vit-lr", type=float, default=1e-3)
    parser.add_argument("--baseline-vit-patience", type=int, default=20)
    # ViT v2 hyperparameters (P5-5 v2 redesign).
    parser.add_argument("--vit-attn-dropout", type=float, default=0.0)
    parser.add_argument("--vit-mlp-dropout", type=float, default=0.0)
    parser.add_argument("--vit-drop-path", type=float, default=0.0)
    parser.add_argument("--vit-use-adamw", action="store_true",
                        help="Use AdamW (weight decay decoupled) instead of Adam for the baseline trainer.")
    parser.add_argument("--vit-weight-decay", type=float, default=0.05)
    parser.add_argument("--vit-beta1", type=float, default=0.9)
    parser.add_argument("--vit-beta2", type=float, default=0.95)
    parser.add_argument("--vit-warmup-frac", type=float, default=0.0,
                        help="Linear LR warmup over this fraction of total epochs.")
    parser.add_argument("--vit-cosine-schedule", action="store_true",
                        help="Cosine LR decay from base_lr to ~0 after warmup.")
    parser.add_argument("--augment-train", action="store_true",
                        help="Apply validity-preserving augmentation to the train split.")
    parser.add_argument("--augment-relabel-digits", action="store_true",
                        help="Permute digit identities consistently. Only safe for baseline_vit_only.")
    parser.add_argument("--augment-prob", type=float, default=1.0,
                        help="Probability of applying augmentation per __getitem__.")

    # P5-5 v4: ViT-style optimiser recipe for the curriculum (not just baseline).
    parser.add_argument("--curriculum-use-adamw", action="store_true",
                        help="Use AdamW (decoupled wd) for all 6 curriculum stages.")
    parser.add_argument("--curriculum-weight-decay", type=float, default=0.05)
    parser.add_argument("--curriculum-beta1", type=float, default=0.9)
    parser.add_argument("--curriculum-beta2", type=float, default=0.95)
    parser.add_argument("--curriculum-warmup-frac", type=float, default=0.0,
                        help="Per-stage linear LR warmup over this fraction of each stage's max_epochs.")
    parser.add_argument("--curriculum-cosine-schedule", action="store_true",
                        help="Per-stage cosine LR decay after warmup.")
    parser.add_argument("--stage5-lr-override", type=float, default=None,
                        help="If set, overrides config.learning_rate for Stage 5 only.")
    parser.add_argument("--stage6-lr-override", type=float, default=None,
                        help="If set, overrides config.reasoner_lr for Stage 6 only.")

    parser.add_argument(
        "--skip-stage5",
        action="store_true",
        help="T1a: skip Stage 5 entirely; Stage 6 runs with group shortcuts only (no valid_puzzle NN).",
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=0.0,
        help="Max gradient norm for clipping (0 = disabled). Use 1.0 for shared-backbone runs.",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--project-name", type=str, default="helix-investigation")
    parser.add_argument("--run-name", type=str, default="")

    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    data_policy = DataPolicy(
        bootstrap_fraction=args.bootstrap_fraction,
        paradigm=args.paradigm,
        stage0_per_class_fraction=args.stage0_per_class_fraction,
    )

    config = HELIXConfig(
        data_dir=args.data_dir,
        visudo_relative_root=args.visudo_relative_root.strip(),
        visudo_split_path_must_contain=args.visudo_split_path_must_contain.strip(),
        puzzle_size=args.puzzle_size,
        num_digits=args.num_digits if args.num_digits is not None else args.puzzle_size,
        data_policy=data_policy,
        digit_head_mode=args.digit_head_mode,
        digit_mnist_symbol_proj_learnable=not args.digit_mnist_symbol_proj_frozen,
        digit_network_arch=args.digit_network_arch,
        learning_rate=args.lr,
        reasoner_lr=args.reasoner_lr,
        batch_size=args.batch_size,
        max_epochs_per_stage=args.max_epochs,
        convergence_window=args.convergence_window,
        convergence_threshold=args.convergence_threshold,
        convergence_patience=args.convergence_patience,
        convergence_eval_delta=args.convergence_eval_delta,
        convergence_patience_min_epochs=args.convergence_patience_min_epochs,
        num_cycles=args.num_cycles,
        bidir_max_iterations=args.bidir_max_iter,
        bidir_convergence_eps=args.bidir_eps,
        puzzle_interval_width_penalty=args.puzzle_width_penalty,
        puzzle_decision_threshold=args.puzzle_threshold,
        puzzle_aggregate=args.puzzle_aggregate,
        cell_or=args.cell_or,
        reasoner_apply_cell_downward=not args.no_reasoner_cell_downward,
        reasoner_force_collapse_bounds=args.reasoner_force_collapse_bounds,
        curriculum_mode=args.curriculum_mode,
        max_epochs_joint=args.max_epochs_joint,
        joint_apply_coupling_ramp=args.joint_apply_coupling_ramp,
        joint_apply_grounder_distill=args.joint_apply_grounder_distill,
        joint_followup_stage5=args.joint_followup_stage5,
        joint_followup_stage6=args.joint_followup_stage6,
        log_helix_health=args.log_helix_health,
        shortcut_direct_target=args.shortcut_direct_target,
        checkpoint_load_path=args.checkpoint_load_path,
        transfer_stage1_only=args.transfer_stage1_only,
        freeze_shortcut_heads=args.freeze_shortcut_heads,
        freeze_puzzle_head=args.freeze_puzzle_head,
        freeze_reasoner_gates=args.freeze_reasoner_gates,
        stage5_teacher=args.stage5_teacher,
        stage5_loss_aggregate=args.stage5_loss_aggregate,
        stage5_loss_terms=args.stage5_loss_terms,
        coupling_schedule=args.coupling_schedule,
        coupling_ramp_epoch_fraction=args.coupling_ramp_epoch_fraction,
        coupling_confidence_gating=args.coupling_confidence_gating,
        coupling_gate_min=args.coupling_gate_min,
        coupling_gate_sharpness=args.coupling_gate_sharpness,
        digit_temperature=args.digit_temperature,
        digit_temperature_json=args.digit_temperature_json.strip(),
        checkpoint_save_path=args.checkpoint_save_path.strip(),
        alpha=args.alpha,
        beta=args.beta,
        pmean_p=args.pmean_p,
        puzzle_head_arch=args.puzzle_head_arch,
        shortcut_head_arch=args.shortcut_head_arch,
        puzzle_rrn_hidden_size=args.puzzle_rrn_hidden_size,
        puzzle_rrn_steps=args.puzzle_rrn_steps,
        use_wandb=not args.no_wandb,
        project_name=args.project_name,
        run_name=args.run_name,
        device=args.device,
        grounder_use_ltntorch=args.grounder_use_ltntorch,
        benchmark_log_dir=args.benchmark_log_dir.strip(),
        benchmark_max_history_per_key=args.benchmark_max_history_per_key,
        benchmark_include_history_in_summary=args.benchmark_full_summary_history,
        puzzle_experiment_dir=args.puzzle_experiment_dir.strip(),
        seed=args.seed,
        stage2_reasoner_train=not args.no_stage2_reasoner_train,
        reasoner_training_neutral_shortcuts=args.reasoner_training_neutral_shortcuts,
        stage4_reasoner_loss_mode=args.stage4_reasoner_loss_mode,
        stage6_reasoner_loss_mode=args.stage6_reasoner_loss_mode,
        skip_stage5=args.skip_stage5,
        grounder_shared_backbone=args.grounder_shared_backbone.strip(),
        shared_backbone_channels=args.shared_backbone_channels,
        vit_num_blocks=args.vit_num_blocks,
        vit_embed_dim=args.vit_embed_dim,
        vit_num_heads=args.vit_num_heads,
        vit_mlp_ratio=args.vit_mlp_ratio,
        vit_digit_head_position=args.vit_digit_head_position,
        baseline_vit_only=args.baseline_vit_only,
        baseline_vit_epochs=args.baseline_vit_epochs,
        baseline_vit_lr=args.baseline_vit_lr,
        baseline_vit_patience=args.baseline_vit_patience,
        vit_attn_dropout=args.vit_attn_dropout,
        vit_mlp_dropout=args.vit_mlp_dropout,
        vit_drop_path=args.vit_drop_path,
        vit_use_adamw=args.vit_use_adamw,
        vit_weight_decay=args.vit_weight_decay,
        vit_beta1=args.vit_beta1,
        vit_beta2=args.vit_beta2,
        vit_warmup_frac=args.vit_warmup_frac,
        vit_cosine_schedule=args.vit_cosine_schedule,
        augment_train=args.augment_train,
        augment_relabel_digits=args.augment_relabel_digits,
        augment_prob=args.augment_prob,
        curriculum_use_adamw=args.curriculum_use_adamw,
        curriculum_weight_decay=args.curriculum_weight_decay,
        curriculum_beta1=args.curriculum_beta1,
        curriculum_beta2=args.curriculum_beta2,
        curriculum_warmup_frac=args.curriculum_warmup_frac,
        curriculum_cosine_schedule=args.curriculum_cosine_schedule,
        stage5_lr_override=args.stage5_lr_override,
        stage6_lr_override=args.stage6_lr_override,
        grad_clip=args.grad_clip,
    )
    return config


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    config = parse_args()
    if config.seed is not None:
        _set_seed(config.seed)
        print(f"Seed: {config.seed}")

    print(f"Device: {config.device}")
    print(f"Puzzle size: {config.puzzle_size}x{config.puzzle_size}")
    print(f"WandB: {'enabled' if config.use_wandb else 'disabled'}")
    print(f"Max epochs/stage: {config.max_epochs_per_stage}")
    print(f"Cycles: {config.num_cycles}")
    print(f"Grounder LTNtorch pMean: {config.grounder_use_ltntorch}")
    print(f"Digit head: {config.digit_network_arch}")
    print(
        "Puzzle head: "
        f"{config.puzzle_head_arch} "
        f"(rrn_hidden={config.puzzle_rrn_hidden_size}, rrn_steps={config.puzzle_rrn_steps})"
    )
    print(f"Bootstrap fraction: {config.data_policy.bootstrap_fraction}")
    print(f"Loss params: alpha={config.alpha}, beta={config.beta}, p={config.pmean_p}")
    print(f"Bidirectional: max_iter={config.bidir_max_iterations}, eps={config.bidir_convergence_eps}")
    print(f"Reasoner cell downward merge: {config.reasoner_apply_cell_downward}")
    print(
        f"Puzzle aggregate: {config.puzzle_aggregate}, cell OR: {config.cell_or}, "
        f"reasoner train neutral shortcuts (stages 4 & 6, puzzle_label): {config.reasoner_training_neutral_shortcuts}"
    )
    print(f"Stage 5: {'SKIPPED (skip_stage5=True)' if config.skip_stage5 else f'enabled (teacher={config.stage5_teacher})'}")
    if (config.grounder_shared_backbone or "").strip():
        print(
            f"Grounder backbone: SHARED [{config.grounder_shared_backbone}] "
            f"channels={config.shared_backbone_channels} (Experiment 2)"
        )
    elif config.shortcut_head_arch == "lenet_cnn":
        print("Grounder shortcuts: lenet_cnn (Experiment 1 hierarchy)")
    print(
        f"Coupling schedule: {config.coupling_schedule} "
        f"(ramp_frac={config.coupling_ramp_epoch_fraction})"
    )
    if config.coupling_confidence_gating:
        print(
            "Coupling confidence gating: on "
            f"(min={config.coupling_gate_min}, sharp={config.coupling_gate_sharpness})"
        )
    if config.digit_temperature is not None or (
        config.digit_temperature_json or ""
    ).strip():
        print(
            "Digit calibration: "
            f"T={config.digit_temperature!r} json={config.digit_temperature_json!r}"
        )
    print(
        "Puzzle decision: "
        f"score=midpoint-{config.puzzle_interval_width_penalty}*width, "
        f"threshold={config.puzzle_decision_threshold}"
    )
    if config.puzzle_experiment_dir:
        print(f"Puzzle experiment dir (post-train): {config.puzzle_experiment_dir}")

    if config.benchmark_log_dir:
        if config.benchmark_max_history_per_key < 0:
            cap_desc = "unlimited"
        elif config.benchmark_max_history_per_key > 0:
            cap_desc = str(config.benchmark_max_history_per_key)
        else:
            cap_desc = str(max(2 * config.convergence_window + 5, 64))
        print(
            f"Benchmark log dir: {config.benchmark_log_dir} "
            f"(history cap per key: {cap_desc}, "
            f"summary embeds history: {config.benchmark_include_history_in_summary})"
        )

    if config.baseline_vit_only:
        from HELIX.train_vit_baseline import train_vit_baseline
        train_vit_baseline(config)
        sys.exit(0)

    trainer = HELIXTrainer(config)
    results = trainer.train()

    if trainer.tracker.benchmark_run_path:
        print(f"Benchmark log: {trainer.tracker.benchmark_run_path}")
    if trainer.last_puzzle_experiment_run_dir:
        print(f"Puzzle experiment run: {trainer.last_puzzle_experiment_run_dir}")

    sys.exit(0)


if __name__ == "__main__":
    main()
