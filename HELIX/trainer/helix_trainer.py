"""HELIX 6-stage alternating Grounder-Reasoner training loop.

Stage 1: Grounder digit bootstrap (10% subset)
Stage 2: Reasoner full graph on puzzle label; shortcut slot uses neutral [1,1]
         (structural-only until shortcuts exist)
Stage 3: Grounder row/col/box shortcuts — MSE vs Reasoner intervals (teacher: no shortcuts)
Stage 4: Reasoner re-training with architectural coupling: fused group nodes =
         LukAnd(structural, shortcut[p,p]) from frozen Grounder NNs
Stage 5: Grounder ValidPuzzleNN (+ rehearsal) with live coupled Reasoner targets
Stage 6: Final Reasoner training with full Grounder coupling (group + puzzle shortcut)

Stages 2–6 repeat for num_cycles.
"""

import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from HELIX.config import HELIXConfig
from HELIX.data.dataset import (
    ViSudoDataset,
    get_bootstrap_subset,
    get_topdown_stage0_subset,
    resolve_visudo_data_dir,
)
from HELIX.grounder.grounder import Grounder
from HELIX.monitoring.calibration import mean_nll_torch, multiclass_ece_torch
from HELIX.monitoring.puzzle_diag import (
    PuzzleDiagAccumulator,
    append_puzzle_jsonl_batch,
    write_puzzle_diag_summary,
)
from HELIX.monitoring.tracker import Tracker
from HELIX.monitoring.width_alarm import (
    WidthAlarmState,
    merge_width_alarm_config_from_json,
    step_width_alarm,
)
from HELIX.reasoner.reasoner import Reasoner


# ---------------------------------------------------------------------------
# Stage-level convergence helpers
# ---------------------------------------------------------------------------

def _deep_cpu_clone(state: Any) -> Any:
    """Recursively clone a state dict (or nested dict of dicts) to CPU tensors."""
    if isinstance(state, torch.Tensor):
        return state.cpu().detach().clone()
    if isinstance(state, dict):
        return {k: _deep_cpu_clone(v) for k, v in state.items()}
    return state  # scalars, strings, etc.


def _deep_to_device(state: Any, device: torch.device) -> Any:
    """Recursively move a cloned state dict back to *device*."""
    if isinstance(state, torch.Tensor):
        return state.to(device)
    if isinstance(state, dict):
        return {k: _deep_to_device(v, device) for k, v in state.items()}
    return state

# Primary eval metric used for patience-based early stopping in each stage.
# All metrics are "higher is better"; the best checkpoint is saved on each
# improvement and restored at the end of the stage.
_STAGE_PRIMARY_METRIC: Dict[int, str] = {
    1: "digit_accuracy",
    2: "reasoner_puzzle_accuracy",
    3: "grounder_group_accuracy_mean",   # mean of row/col/box grounder accuracy
    4: "reasoner_puzzle_accuracy",
    5: "grounder_puzzle_accuracy",
    6: "reasoner_puzzle_accuracy",
}


class _PatienceState:
    """Best-model checkpoint + patience counter for one training stage.

    Saves grounder and reasoner state dicts to CPU on every improvement.
    Call ``step()`` after each epoch's eval; it returns True when patience
    is exhausted (caller should break the epoch loop).  Call ``restore()``
    after the loop to reload the best weights.
    """

    def __init__(
        self,
        metric: str,
        patience: int,
        delta: float,
        device: torch.device,
    ) -> None:
        self.metric = metric
        self.patience = patience
        self.delta = delta
        self.device = device
        self._best_val: float = float("-inf")
        self._counter: int = 0
        self._best_grounder: Optional[Dict[str, torch.Tensor]] = None
        self._best_reasoner: Optional[Dict[str, torch.Tensor]] = None

    @property
    def best_val(self) -> float:
        return self._best_val

    def step(
        self,
        eval_m: Dict[str, float],
        grounder: Any,
        reasoner: Any,
    ) -> bool:
        """Update state; returns True when patience is exhausted."""
        val = eval_m.get(self.metric, float("-inf"))
        if val > self._best_val + self.delta:
            self._best_val = val
            self._counter = 0
            # _deep_cpu_clone handles both flat (Reasoner: nn.Module) and
            # nested (Grounder: custom dict-of-dicts) state_dict formats.
            self._best_grounder = _deep_cpu_clone(grounder.state_dict())
            self._best_reasoner = _deep_cpu_clone(reasoner.state_dict())
            return False
        self._counter += 1
        return self._counter >= self.patience

    def restore(self, grounder: Any, reasoner: Any) -> None:
        """Load best checkpoint back onto the training device."""
        if self._best_grounder is not None:
            grounder.load_state_dict(_deep_to_device(self._best_grounder, self.device))
        if self._best_reasoner is not None:
            reasoner.load_state_dict(_deep_to_device(self._best_reasoner, self.device))


class HELIXTrainer:
    def __init__(self, config: HELIXConfig):
        self.config = config
        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

        self._visudo_root = resolve_visudo_data_dir(
            config.data_dir, config.visudo_relative_root
        )
        _pmc = config.visudo_split_path_must_contain
        self.train_dataset = ViSudoDataset(
            self._visudo_root,
            split="train",
            puzzle_size=config.puzzle_size,
            path_must_contain=_pmc,
        )
        if bool(getattr(config, "augment_train", False)):
            from HELIX.data.augment import AugmentedViSudoDataset
            self.train_dataset = AugmentedViSudoDataset(
                self.train_dataset,
                seed=config.seed if config.seed is not None else 0,
                relabel_digits=bool(getattr(config, "augment_relabel_digits", False)),
                prob=float(getattr(config, "augment_prob", 1.0)),
            )
            print(
                f"  Augmentation: validity-preserving permutations on train split "
                f"(relabel_digits={config.augment_relabel_digits}, prob={config.augment_prob})"
            )
        self.test_dataset = ViSudoDataset(
            self._visudo_root,
            split="test",
            puzzle_size=config.puzzle_size,
            path_must_contain=_pmc,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=False,
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            drop_last=False,
        )

        self.valid_dataset = ViSudoDataset(
            self._visudo_root,
            split="valid",
            puzzle_size=config.puzzle_size,
            path_must_contain=_pmc,
        )
        self.valid_loader = DataLoader(
            self.valid_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            drop_last=False,
        )

        paradigm = (config.data_policy.paradigm or "ground_up").strip().lower()
        if paradigm == "top_down":
            bootstrap_subset, stage0_mask = get_topdown_stage0_subset(
                self.train_dataset,
                config.data_policy,
                num_digits=config.num_digits,
                seed=config.seed,
            )
            self._stage0_paradigm = "top_down"
            n_labeled = int(stage0_mask.sum())
            print(
                f"  Top-down Stage 0: {len(bootstrap_subset)} puzzles, "
                f"{n_labeled} labeled cells (per_class_fraction="
                f"{config.data_policy.stage0_per_class_fraction})"
            )
        elif paradigm == "ground_up":
            bootstrap_subset = get_bootstrap_subset(
                self.train_dataset, config.data_policy, seed=config.seed
            )
            self._stage0_paradigm = "ground_up"
        else:
            raise ValueError(
                f"data_policy.paradigm must be 'ground_up' or 'top_down', got {paradigm!r}"
            )
        self.bootstrap_loader = DataLoader(
            bootstrap_subset,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=False,
        )

        self.grounder = Grounder(config, self.device)
        self.reasoner = Reasoner(config).to(self.device)
        self.tracker = Tracker(config)
        self.last_puzzle_experiment_run_dir: Optional[str] = None
        self._digit_temperature_from_json: Optional[float] = None
        self._stage2_width_early_stopped = False
        self._apply_width_alarm_config_path()
        self._maybe_load_checkpoint()
        self._apply_transfer_freezes()

    def _maybe_load_checkpoint(self) -> None:
        """P5-2: load a pretrained grounder + reasoner checkpoint, if requested."""
        raw = (self.config.checkpoint_load_path or "").strip()
        if not raw:
            return
        ckpt_path = Path(raw)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"checkpoint_load_path not found: {ckpt_path}")
        state = torch.load(str(ckpt_path), map_location=self.device)
        # Stage 5 / RRN / shortcut networks may not exist yet at construction time;
        # add the missing ones lazily so the checkpoint can be fully loaded.
        gstate = state.get("grounder_state", {})
        if any(k.startswith("registry.valid_row") for k in gstate) and not self._has_shortcut_networks():
            self.grounder.add_shortcut_networks()
        if any(k.startswith("registry.valid_puzzle") for k in gstate) and not self._has_puzzle_network():
            self.grounder.add_puzzle_network()
        missing, unexpected = self.grounder.load_state_dict(gstate, strict=False)
        if missing or unexpected:
            print(
                f"  [ckpt] grounder load: {len(missing)} missing, "
                f"{len(unexpected)} unexpected"
            )
        rstate = state.get("reasoner_state", {})
        rmissing, runexpected = self.reasoner.load_state_dict(rstate, strict=False)
        if rmissing or runexpected:
            print(
                f"  [ckpt] reasoner load: {len(rmissing)} missing, "
                f"{len(runexpected)} unexpected"
            )
        print(f"  [ckpt] Loaded checkpoint from {ckpt_path}")

    def _apply_transfer_freezes(self) -> None:
        """P5-2: per-component freezes applied once at construction.

        These are honoured by every optimiser the trainer creates because they call
        ``get_trainable_parameters()`` / iterate over ``.parameters()`` after the
        ``requires_grad`` flags have been set here.
        """
        cfg = self.config
        if cfg.freeze_shortcut_heads:
            for name in ("valid_row", "valid_col", "valid_box"):
                if name in self.grounder.registry:
                    for p in self.grounder.registry[name].network.parameters():
                        p.requires_grad = False
            if self.grounder.shared_module is not None and self.grounder.shared_module.group_heads is not None:
                for p in self.grounder.shared_module.group_heads.parameters():
                    p.requires_grad = False
        if cfg.freeze_puzzle_head:
            if "valid_puzzle" in self.grounder.registry:
                for p in self.grounder.registry["valid_puzzle"].network.parameters():
                    p.requires_grad = False
            if self.grounder.shared_module is not None and self.grounder.shared_module.puzzle_head is not None:
                for p in self.grounder.shared_module.puzzle_head.parameters():
                    p.requires_grad = False
                if self.grounder.shared_module.puzzle_pos_embed is not None:
                    self.grounder.shared_module.puzzle_pos_embed.requires_grad = False
        if cfg.freeze_reasoner_gates:
            for p in self.reasoner.parameters():
                p.requires_grad = False
        if any([cfg.freeze_shortcut_heads, cfg.freeze_puzzle_head, cfg.freeze_reasoner_gates]):
            print(
                f"  [transfer freeze] shortcut_heads={cfg.freeze_shortcut_heads}, "
                f"puzzle_head={cfg.freeze_puzzle_head}, "
                f"reasoner_gates={cfg.freeze_reasoner_gates}"
            )

    def _apply_width_alarm_config_path(self) -> None:
        raw = (self.config.width_alarm_config_path or "").strip()
        if not raw:
            return
        path = Path(raw)
        if not path.is_file():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        thr, spike = merge_width_alarm_config_from_json(data)
        if thr is not None:
            self.config.width_alarm_threshold = thr
        if spike is not None:
            self.config.width_spike_abs_delta = spike

    def _handle_stage2_width_eval_alarm(
        self,
        state_holder: List[WidthAlarmState],
        eval_m: Dict[str, float],
        epoch: int,
    ) -> bool:
        """After Stage 2 ``log_eval``. Returns True to break the epoch loop (early stop)."""
        cfg = self.config
        if not cfg.width_alarm_enabled:
            return False
        if cfg.width_alarm_threshold is None and cfg.width_spike_abs_delta is None:
            return False
        raw_w = eval_m.get("reasoner_puzzle_width_mean")
        if raw_w is None:
            return False

        st, details = step_width_alarm(
            state_holder[0],
            float(raw_w),
            width_alarm_threshold=cfg.width_alarm_threshold,
            width_spike_abs_delta=cfg.width_spike_abs_delta,
            patience_evals=cfg.width_alarm_patience_evals,
        )
        state_holder[0] = st
        if details is None:
            return False

        self.tracker.log_width_alarm(2, epoch, details)
        reasons = details.get("reasons", [])
        print(
            f"  [width_alarm] Stage 2 epoch {epoch + 1}: {reasons} "
            f"(effective_width={details.get('effective_width', float('nan')):.6g})"
        )
        if cfg.width_early_stop_stage2:
            self._stage2_width_early_stopped = True
            print(
                "  [width_alarm] Early stopping Stage 2 (width_early_stop_stage2=True); "
                "non-standard protocol trace."
            )
            return True
        return False

    def _has_shortcut_networks(self) -> bool:
        return self.grounder.has_shortcut_networks()

    def _has_puzzle_network(self) -> bool:
        return self.grounder.has_puzzle_network()

    def _effective_digit_temperature(self) -> Optional[float]:
        if self.config.digit_temperature is not None:
            return float(self.config.digit_temperature)
        path = (self.config.digit_temperature_json or "").strip()
        if not path:
            return None
        if self._digit_temperature_from_json is None:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._digit_temperature_from_json = float(data["temperature"])
        return self._digit_temperature_from_json

    def _coupling_schedule_strength(self, stage: int, epoch: int) -> float:
        if stage not in (4, 6):
            return 1.0
        sch = self.config.coupling_schedule
        if sch == "constant":
            return 1.0
        me = max(1, int(self.config.max_epochs_per_stage))
        frac = max(1e-6, min(1.0, float(self.config.coupling_ramp_epoch_fraction)))
        n_ramp = max(1, int(me * frac))
        progress = min(1.0, float(epoch + 1) / float(n_ramp))
        if sch == "linear_ramp":
            return progress
        if sch == "cosine":
            return 0.5 * (1.0 - math.cos(math.pi * progress))
        raise ValueError(
            f"Unknown coupling_schedule={sch!r}; expected constant|linear_ramp|cosine"
        )

    def _confidence_gate_from_digit_probs(
        self, digit_probs: torch.Tensor
    ) -> torch.Tensor:
        """Per-sample gate in [gate_min, 1]; high when mean max digit prob is high."""
        conf_cells = digit_probs.amax(dim=-1)
        mean_conf = conf_cells.mean(dim=-1)
        gmin = float(self.config.coupling_gate_min)
        k = float(self.config.coupling_gate_sharpness)
        w = torch.sigmoid(k * (mean_conf - 0.5))
        return gmin + (1.0 - gmin) * w

    def _modulate_shortcut_q(
        self,
        q: torch.Tensor,
        *,
        coupling_scale: float,
        digit_probs_for_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if coupling_scale < 1.0 - 1e-9:
            q = 1.0 - coupling_scale * (1.0 - q)
        if self.config.coupling_confidence_gating and digit_probs_for_gate is not None:
            gate = self._confidence_gate_from_digit_probs(digit_probs_for_gate)
            q = 1.0 - gate * (1.0 - q)
        return q

    def _get_digit_probs_from_batch(self, batch: dict) -> torch.Tensor:
        """Return digit probs (B, ps*ps, nd) — shared-backbone aware."""
        if self.grounder.shared_module is not None:
            grid_img = batch["grid_image"].to(self.device)
            return self.grounder.shared_module.forward_digit(grid_img)
        digit_nn = self.grounder.registry["digit"].network
        imgs = batch["cell_images"].to(self.device)
        flat = imgs.view(-1, 28, 28)
        probs = digit_nn(flat)
        return probs.view(imgs.shape[0], -1, self.config.num_digits)

    def _shortcut_q_from_p(self, p: torch.Tensor) -> torch.Tensor:
        """Convert grounder shortcut output ``p`` to Reasoner-readable bound ``q``.

        - Default: invert ``dual_loss_to_target`` via ``q = 1 − (α+β)(1−p)/α``,
          recovering the [0, 1] truth range from the compressed [β/(α+β), 1]
          training target.
        - When ``shortcut_direct_target`` is set: identity ``q = p.clamp(0, 1)``.
          Matches the direct-target grounder training (midpoint MSE) so the
          shortcut already lives in [0, 1] and no inversion is needed.
        """
        if self.config.shortcut_direct_target:
            return p.clamp(0.0, 1.0)
        a = float(self.config.alpha)
        b = float(self.config.beta)
        if a == 0.0:
            raise ValueError("config.alpha must be non-zero for dual-loss inversion")
        return (1.0 - (a + b) * (1.0 - p) / a).clamp(0.0, 1.0)

    def _shortcut_bounds_from_batch(
        self,
        batch: dict,
        grad: bool,
        *,
        coupling_scale: float = 1.0,
        digit_probs_for_gate: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Build per-group [lower, upper] evidence for the Reasoner.

        Shortcut NNs are trained to output a scalar p that matches a target
        derived from the Reasoner teacher bounds (see
        ``Grounder.shortcut_train_target``):

        - Default: target = ``1 - dual_loss(lo, hi)``, range ``[β/(α+β), 1]``.
          Forward uses ``q = _shortcut_q_from_p(p)`` to invert this compression
          back into ``[0, 1]`` for LukAnd fusion.
        - With ``config.shortcut_direct_target``: target = ``(lo+hi)/2`` and the
          forward is the identity ``q = p`` (no inversion). See
          [shortcut_direct_target_ablation.md].

        Returned bounds are degenerate ``[q, q]`` per group.
        """
        ps = self.config.puzzle_size
        row_imgs = batch["row_images"].to(self.device)
        col_imgs = batch["col_images"].to(self.device)
        box_imgs = batch["box_images"].to(self.device)

        ctx = nullcontext() if grad else torch.no_grad()
        sb: Dict[str, torch.Tensor] = {}
        a = float(self.config.alpha)
        if a == 0.0 and not self.config.shortcut_direct_target:
            raise ValueError("config.alpha must be non-zero for dual-loss inversion")

        with ctx:
            if self.grounder.shared_module is not None:
                # Shared backbone: single backbone pass for all groups.
                grid_img = batch["grid_image"].to(self.device)
                group_probs = self.grounder.compute_all_group_probs_shared(grid_img)
                for name, p in group_probs.items():
                    q = self._shortcut_q_from_p(p)
                    q = self._modulate_shortcut_q(
                        q, coupling_scale=coupling_scale,
                        digit_probs_for_gate=digit_probs_for_gate,
                    )
                    sb[name] = torch.stack([q, q], dim=-1)
                return sb

            for k in range(ps):
                p = self.grounder.forward_shortcut("valid_row", row_imgs[:, k]).squeeze(-1)
                q = self._shortcut_q_from_p(p)
                q = self._modulate_shortcut_q(
                    q, coupling_scale=coupling_scale,
                    digit_probs_for_gate=digit_probs_for_gate,
                )
                sb[f"row_{k}"] = torch.stack([q, q], dim=-1)
            for k in range(ps):
                p = self.grounder.forward_shortcut("valid_col", col_imgs[:, k]).squeeze(-1)
                q = self._shortcut_q_from_p(p)
                q = self._modulate_shortcut_q(
                    q, coupling_scale=coupling_scale,
                    digit_probs_for_gate=digit_probs_for_gate,
                )
                sb[f"col_{k}"] = torch.stack([q, q], dim=-1)
            for k in range(ps):
                p = self.grounder.forward_shortcut("valid_box", box_imgs[:, k]).squeeze(-1)
                q = self._shortcut_q_from_p(p)
                q = self._modulate_shortcut_q(
                    q, coupling_scale=coupling_scale,
                    digit_probs_for_gate=digit_probs_for_gate,
                )
                sb[f"box_{k}"] = torch.stack([q, q], dim=-1)
        return sb

    def _puzzle_shortcut_bounds_from_batch(
        self,
        batch: dict,
        grad: bool,
        *,
        coupling_scale: float = 1.0,
        digit_probs_for_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build puzzle [lower, upper] evidence for the Reasoner.

        See ``_shortcut_bounds_from_batch`` for the dual-loss inversion vs
        direct-target rationale (controlled by ``config.shortcut_direct_target``).
        """
        if not self._has_puzzle_network():
            raise RuntimeError("valid_puzzle network is not available")
        grid_img = batch["grid_image"].to(self.device)
        ctx = nullcontext() if grad else torch.no_grad()
        with ctx:
            if self.grounder.shared_module is not None:
                p = self.grounder.compute_puzzle_prob_shared(grid_img)
            else:
                p = self.grounder.forward_shortcut("valid_puzzle", grid_img).squeeze(-1)
            q = self._shortcut_q_from_p(p)
            q = self._modulate_shortcut_q(
                q,
                coupling_scale=coupling_scale,
                digit_probs_for_gate=digit_probs_for_gate,
            )
        return torch.stack([q, q], dim=-1)

    def _puzzle_pred_from_bounds(
        self, puzzle_bounds: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Interval-width adjusted decision score + binary prediction."""
        lower = puzzle_bounds[:, 0]
        upper = puzzle_bounds[:, 1]
        midpoint = 0.5 * (lower + upper)
        width = upper - lower
        score = midpoint - self.config.puzzle_interval_width_penalty * width
        pred = (score > self.config.puzzle_decision_threshold).long()
        return pred, score

    # ------------------------------------------------------------------
    # HELIX Health Metrics — extra eval passes
    # See HELIX/docs/research/helix_health_metrics.md
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _eval_reasoner_puzzle_with_override(
        self, loader, digit_source: str
    ) -> float:
        """Return reasoner puzzle accuracy under a controlled digit source.

        ``digit_source``:
          - 'oracle'      : one_hot(cell_labels) as digit_probs (Baseline-Digit
            ceiling for the current Reasoner / shortcuts state).
          - 'network_no_shortcuts' : current digit head's probs, but the
            Reasoner is forced to use ``shortcut_bounds=None`` and
            ``puzzle_shortcut_bounds=None`` — i.e., the Stage-5 digits_only
            teacher signal.

        Returns the raw accuracy on ``loader``. Both branches set the
        Reasoner to eval mode and disable grad.
        """
        if digit_source not in ("oracle", "network_no_shortcuts"):
            raise ValueError(f"unknown digit_source={digit_source!r}")
        was_training = self.reasoner.training
        self.reasoner.eval()
        nd = self.config.num_digits
        correct = 0
        total = 0
        try:
            for batch in loader:
                puzzle_labels = batch["puzzle_label"].to(self.device)
                if digit_source == "oracle":
                    cell_labels = batch["cell_labels"].to(self.device)
                    flat = cell_labels.view(cell_labels.shape[0], -1).long().clamp(0, nd - 1)
                    digit_probs = F.one_hot(flat, num_classes=nd).float()
                else:
                    digit_probs = self._get_digit_probs_from_batch(batch)
                scores = self.reasoner.get_all_bounds(
                    digit_probs, shortcut_bounds=None, puzzle_shortcut_bounds=None
                )
                pred, _ = self._puzzle_pred_from_bounds(scores["puzzle"])
                correct += (pred == puzzle_labels).sum().item()
                total += puzzle_labels.numel()
        finally:
            if was_training:
                self.reasoner.train()
        return correct / max(total, 1)

    def _log_helix_health(self, stage: int, eval_m: Dict[str, float]) -> None:
        """Compute and log SCS / TAR / ICRE / HHS for ``stage``.

        Two extra eval passes (~5% wall-clock overhead per stage). See
        HELIX/docs/research/helix_health_metrics.md.
        """
        if not self.config.log_helix_health:
            return
        from HELIX.monitoring.helix_health import compute_helix_health

        oracle_acc = self._eval_reasoner_puzzle_with_override(
            self.test_loader, digit_source="oracle"
        )
        teacher_acc = self._eval_reasoner_puzzle_with_override(
            self.test_loader, digit_source="network_no_shortcuts"
        )
        prev_running = getattr(self, "_helix_hhs_running", None)
        record = compute_helix_health(
            stage=stage,
            eval_m=eval_m,
            reasoner_oracle_puzzle_acc=oracle_acc,
            stage5_teacher_puzzle_acc=teacher_acc,
            prev_hhs_running=prev_running,
        )
        self._helix_hhs_running = record.hhs_running
        self.tracker.log_eval(record.to_log_dict(), stage=stage)
        flag_summary = (
            " (" + ", ".join(f"{k}={v}" for k, v in record.flags.items()) + ")"
            if record.flags else ""
        )
        print(
            f"  [health] stage={stage} "
            f"SCS={record.scs:.3f} "
            f"TAR3={record.tar_stage3:.3f} TAR5={record.tar_stage5:.3f} "
            f"ICRE={record.icre:.3f} HHS={record.hhs:.3f} "
            f"HHS_run={record.hhs_running:.3f}{flag_summary}"
        )

    # ------------------------------------------------------------------
    # Reasoner distillation (Idea 2: no puzzle_label supervision)
    # ------------------------------------------------------------------

    def _reasoner_distill_loss_from_grounder_evidence(
        self,
        *,
        digit_probs: torch.Tensor,
        shortcut_bounds: Dict[str, torch.Tensor],
        puzzle_shortcut_bounds_forward: Optional[torch.Tensor],
        target_group_bounds: Dict[str, torch.Tensor],
        puzzle_shortcut_bounds_target: torch.Tensor,
        include_puzzle_loss: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Distill Reasoner fused bounds to match grounder shortcut evidence.

        The target for group nodes is degenerate evidence:
          target_group_bounds[name] == shortcut_bounds[name] == [q,q]

        The target for the puzzle node is computed deterministically from the
        group targets via the reasoner's fixed puzzle_gate + puzzle_fusion_gate.
        """

        all_bounds = self.reasoner.forward(
            digit_probs,
            shortcut_bounds=shortcut_bounds,
            puzzle_shortcut_bounds=puzzle_shortcut_bounds_forward,
        )

        group_names = self.reasoner._group_names  # ordered: row_*, col_*, box_*
        # Group MSE: encourage fused group intervals to match grounder evidence.
        group_mse = 0.0
        for name in group_names:
            out_b = all_bounds[name]
            tgt_b = target_group_bounds[name]
            group_mse = group_mse + ((out_b - tgt_b) ** 2).mean()
        group_mse = group_mse / max(len(group_names), 1)

        # Puzzle target computed from group targets (and provided puzzle shortcut evidence).
        all_gv_targets = torch.stack(
            [target_group_bounds[name] for name in group_names], dim=-2
        )
        structural_puzzle_target = self.reasoner.puzzle_gate.forward_upward(
            all_gv_targets
        )
        puzzle_pair_target = torch.stack(
            [structural_puzzle_target, puzzle_shortcut_bounds_target], dim=-2
        )
        puzzle_target_bounds = self.reasoner.puzzle_fusion_gate.forward_upward(
            puzzle_pair_target
        )

        puzzle_mse = ((all_bounds["puzzle"] - puzzle_target_bounds) ** 2).mean()
        total_loss = group_mse + (puzzle_mse if include_puzzle_loss else 0.0)

        metrics: Dict[str, float] = {
            "reasoner_loss": float(total_loss.item()),
            "distill_group_mse": float(group_mse.item()),
            "distill_puzzle_mse": float(puzzle_mse.item()),
            "puzzle_lower": float(all_bounds["puzzle"][:, 0].mean().item()),
            "puzzle_upper": float(all_bounds["puzzle"][:, 1].mean().item()),
        }
        for name in group_names:
            b = all_bounds[name]
            metrics[f"{name}_lower"] = float(b[:, 0].mean().item())
            metrics[f"{name}_upper"] = float(b[:, 1].mean().item())

        return total_loss, metrics

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _reasoner_forward_for_eval(
        self,
        digit_probs: torch.Tensor,
        batch: dict,
        coupling: str,
        *,
        coupling_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Route shortcut / puzzle shortcut tensors by ablation ``coupling`` mode."""
        gate_probs = (
            digit_probs if self.config.coupling_confidence_gating else None
        )
        if coupling == "full":
            if self._has_shortcut_networks():
                sb = self._shortcut_bounds_from_batch(
                    batch,
                    grad=False,
                    coupling_scale=coupling_scale,
                    digit_probs_for_gate=gate_probs,
                )
                puzzle_sb = None
                if self._has_puzzle_network():
                    puzzle_sb = self._puzzle_shortcut_bounds_from_batch(
                        batch,
                        grad=False,
                        coupling_scale=coupling_scale,
                        digit_probs_for_gate=gate_probs,
                    )
                return self.reasoner.forward(
                    digit_probs,
                    shortcut_bounds=sb,
                    puzzle_shortcut_bounds=puzzle_sb,
                )
            return self.reasoner.forward(
                digit_probs,
                shortcut_bounds=None,
                puzzle_shortcut_bounds=None,
            )
        if coupling == "none":
            return self.reasoner.forward(
                digit_probs,
                shortcut_bounds=None,
                puzzle_shortcut_bounds=None,
            )
        if coupling == "group_only":
            if self._has_shortcut_networks():
                sb = self._shortcut_bounds_from_batch(
                    batch,
                    grad=False,
                    coupling_scale=coupling_scale,
                    digit_probs_for_gate=gate_probs,
                )
                return self.reasoner.forward(
                    digit_probs,
                    shortcut_bounds=sb,
                    puzzle_shortcut_bounds=None,
                )
            return self.reasoner.forward(
                digit_probs,
                shortcut_bounds=None,
                puzzle_shortcut_bounds=None,
            )
        if coupling == "puzzle_only":
            puzzle_sb = None
            if self._has_puzzle_network():
                puzzle_sb = self._puzzle_shortcut_bounds_from_batch(
                    batch,
                    grad=False,
                    coupling_scale=coupling_scale,
                    digit_probs_for_gate=gate_probs,
                )
            return self.reasoner.forward(
                digit_probs,
                shortcut_bounds=None,
                puzzle_shortcut_bounds=puzzle_sb,
            )
        raise ValueError(
            f"Unknown coupling={coupling!r}; expected full|none|group_only|puzzle_only"
        )

    @torch.no_grad()
    def evaluate_all(
        self,
        loader: DataLoader,
        stage: int,
        *,
        digit_source: str = "network",
        coupling: str = "full",
        puzzle_per_sample_jsonl: Optional[str] = None,
        puzzle_diag_summary_json: Optional[str] = None,
        puzzle_jsonl_mode: str = "w",
        diag_variant: str = "",
    ) -> Dict[str, float]:
        """Evaluate Reasoner and Grounder metrics with interval-width puzzle scoring.

        When ``puzzle_per_sample_jsonl`` is set, each batch appends one JSON object
        per puzzle to that file and flushes (no in-memory buffer of all rows).
        Optional ``puzzle_diag_summary_json`` writes O(1) aggregate confusion/stats.
        """
        if digit_source not in ("network", "oracle"):
            raise ValueError(
                f"digit_source={digit_source!r}; expected network|oracle"
            )
        if puzzle_jsonl_mode not in ("w", "a"):
            raise ValueError("puzzle_jsonl_mode must be 'w' or 'a'")

        digit_nn = self.grounder.registry["digit"].network
        digit_nn.eval()
        self.reasoner.eval()

        ps = self.config.puzzle_size
        nd = self.config.num_digits

        digit_correct = 0
        digit_total = 0
        per_class_correct = [0] * nd
        per_class_total = [0] * nd
        row_correct = col_correct = box_correct = 0
        row_lower_sum = row_upper_sum = 0.0
        col_lower_sum = col_upper_sum = 0.0
        box_lower_sum = box_upper_sum = 0.0
        grounder_row_correct = grounder_col_correct = grounder_box_correct = 0
        reasoner_puzzle_correct = 0
        grounder_puzzle_correct = 0
        puzzle_score_sum = 0.0
        puzzle_width_sum = 0.0
        puzzle_lower_sum = 0.0
        puzzle_upper_sum = 0.0
        total_groups = 0
        total_puzzles = 0

        # Confidence cohort diagnostics: split puzzles by mean max digit
        # probability (computed from digit softmax) to measure whether
        # confidence-gated coupling helps specifically on low-confidence
        # samples.
        do_gate_cohorts = digit_source == "network"
        gate_low_correct = gate_high_correct = 0
        gate_low_total = gate_high_total = 0
        gate_low_gate_sum = gate_high_gate_sum = 0.0
        gate_low_conf_sum = gate_high_conf_sum = 0.0
        gate_low_width_sum = gate_high_width_sum = 0.0
        gate_low_lower_sum = gate_low_upper_sum = 0.0
        gate_high_lower_sum = gate_high_upper_sum = 0.0
        gate_low_score_sum = gate_high_score_sum = 0.0

        need_diag = bool(puzzle_per_sample_jsonl or puzzle_diag_summary_json)
        accum = PuzzleDiagAccumulator() if need_diag else None
        jsonl_fp = None
        sample_offset = 0
        eval_T = self._effective_digit_temperature()
        logits_chunks: List[torch.Tensor] = []
        labels_chunks: List[torch.Tensor] = []
        last_scores: Optional[Dict[str, torch.Tensor]] = None

        try:
            if puzzle_per_sample_jsonl:
                p = Path(puzzle_per_sample_jsonl)
                p.parent.mkdir(parents=True, exist_ok=True)
                jsonl_fp = p.open(puzzle_jsonl_mode, encoding="utf-8")

            for batch in loader:
                imgs = batch["cell_images"].to(self.device)
                labels = batch["cell_labels"].to(self.device)
                row_valid = batch["row_valid"].to(self.device)
                col_valid = batch["col_valid"].to(self.device)
                box_valid = batch["box_valid"].to(self.device)
                puzzle_labels = batch["puzzle_label"].to(self.device)
                row_imgs = batch["row_images"].to(self.device)
                col_imgs = batch["col_images"].to(self.device)
                box_imgs = batch["box_images"].to(self.device)
                low_mask = high_mask = None
                gate = None
                mean_conf = None

                flat_imgs = imgs.view(-1, 28, 28)
                flat_labels = labels.view(-1)
                grid_img_eval = batch["grid_image"].to(self.device) if self.grounder.shared_module is not None else None
                if digit_source == "oracle":
                    digit_probs = (
                        F.one_hot(
                            labels.long().clamp(0, nd - 1),
                            num_classes=nd,
                        )
                        .float()
                        .view(imgs.shape[0], -1, nd)
                    )
                    preds = digit_probs.reshape(-1, nd).argmax(dim=-1)
                else:
                    if self.grounder.shared_module is not None:
                        logits_bpn = self.grounder.shared_module.forward_digit_logits(grid_img_eval)
                        logits_flat = logits_bpn.reshape(-1, nd)
                    else:
                        logits_flat = digit_nn.forward_logits(flat_imgs)
                    if eval_T is not None and eval_T > 0:
                        probs = F.softmax(logits_flat / eval_T, dim=-1)
                    else:
                        probs = F.softmax(logits_flat, dim=-1)
                    preds = probs.argmax(dim=-1)
                    digit_probs = probs.view(imgs.shape[0], -1, nd)
                    logits_chunks.append(logits_flat.detach().cpu())
                    labels_chunks.append(flat_labels.detach().cpu())

                    if do_gate_cohorts:
                        # (B,) mean max digit confidence across cells.
                        mean_conf = digit_probs.amax(dim=-1).mean(dim=-1)
                        gate = self._confidence_gate_from_digit_probs(digit_probs)
                        low_mask = mean_conf <= 0.5
                        high_mask = ~low_mask

                digit_correct += (preds == flat_labels).sum().item()
                digit_total += flat_labels.numel()

                for d in range(nd):
                    mask = flat_labels == d
                    if mask.sum() > 0:
                        per_class_correct[d] += (preds[mask] == d).sum().item()
                        per_class_total[d] += mask.sum().item()

                scores = self._reasoner_forward_for_eval(
                    digit_probs, batch, coupling
                )
                last_scores = scores

                bs = imgs.shape[0]
                for r in range(ps):
                    rb = scores[f"row_{r}"]
                    row_correct += ((rb[:, 0] > 0.5).long() == row_valid[:, r]).sum().item()
                    row_lower_sum += rb[:, 0].sum().item()
                    row_upper_sum += rb[:, 1].sum().item()
                for c in range(ps):
                    cb = scores[f"col_{c}"]
                    col_correct += ((cb[:, 0] > 0.5).long() == col_valid[:, c]).sum().item()
                    col_lower_sum += cb[:, 0].sum().item()
                    col_upper_sum += cb[:, 1].sum().item()
                for b in range(ps):
                    bb = scores[f"box_{b}"]
                    box_correct += ((bb[:, 0] > 0.5).long() == box_valid[:, b]).sum().item()
                    box_lower_sum += bb[:, 0].sum().item()
                    box_upper_sum += bb[:, 1].sum().item()

                total_groups += bs * ps

                if self._has_shortcut_networks():
                    if self.grounder.shared_module is not None:
                        grp_probs = self.grounder.compute_all_group_probs_shared(grid_img_eval)
                        for k in range(ps):
                            grounder_row_correct += ((grp_probs[f"row_{k}"] > 0.5).long() == row_valid[:, k]).sum().item()
                            grounder_col_correct += ((grp_probs[f"col_{k}"] > 0.5).long() == col_valid[:, k]).sum().item()
                            grounder_box_correct += ((grp_probs[f"box_{k}"] > 0.5).long() == box_valid[:, k]).sum().item()
                    else:
                        for k in range(ps):
                            gr = self.grounder.forward_shortcut("valid_row", row_imgs[:, k]).squeeze(-1)
                            grounder_row_correct += ((gr > 0.5).long() == row_valid[:, k]).sum().item()
                            gc = self.grounder.forward_shortcut("valid_col", col_imgs[:, k]).squeeze(-1)
                            grounder_col_correct += ((gc > 0.5).long() == col_valid[:, k]).sum().item()
                            gb = self.grounder.forward_shortcut("valid_box", box_imgs[:, k]).squeeze(-1)
                            grounder_box_correct += ((gb > 0.5).long() == box_valid[:, k]).sum().item()

                pred_puzzle_reasoner, puzzle_score = self._puzzle_pred_from_bounds(
                    scores["puzzle"]
                )
                reasoner_puzzle_correct += (
                    pred_puzzle_reasoner == puzzle_labels
                ).sum().item()
                puzzle_score_sum += puzzle_score.sum().item()
                puzzle_lower_sum += scores["puzzle"][:, 0].sum().item()
                puzzle_upper_sum += scores["puzzle"][:, 1].sum().item()
                puzzle_width_sum += (
                    scores["puzzle"][:, 1] - scores["puzzle"][:, 0]
                ).sum().item()

                if do_gate_cohorts and low_mask is not None and high_mask is not None:
                    # Per-cohort puzzle metrics on confidence-defined subsets.
                    low_p = puzzle_labels[low_mask]
                    high_p = puzzle_labels[high_mask]

                    low_pred = pred_puzzle_reasoner[low_mask]
                    high_pred = pred_puzzle_reasoner[high_mask]

                    gate_low_total += int(low_p.numel())
                    gate_high_total += int(high_p.numel())
                    gate_low_correct += (low_pred == low_p).sum().item()
                    gate_high_correct += (high_pred == high_p).sum().item()

                    gate_low_gate_sum += float(gate[low_mask].sum().item())
                    gate_high_gate_sum += float(gate[high_mask].sum().item())
                    gate_low_conf_sum += float(mean_conf[low_mask].sum().item())
                    gate_high_conf_sum += float(mean_conf[high_mask].sum().item())

                    sc_low = puzzle_score[low_mask]
                    sc_high = puzzle_score[high_mask]
                    gate_low_score_sum += float(sc_low.sum().item())
                    gate_high_score_sum += float(sc_high.sum().item())

                    lo_low = scores["puzzle"][low_mask, 0]
                    hi_low = scores["puzzle"][low_mask, 1]
                    lo_high = scores["puzzle"][high_mask, 0]
                    hi_high = scores["puzzle"][high_mask, 1]

                    gate_low_lower_sum += float(lo_low.sum().item())
                    gate_low_upper_sum += float(hi_low.sum().item())
                    gate_high_lower_sum += float(lo_high.sum().item())
                    gate_high_upper_sum += float(hi_high.sum().item())

                    gate_low_width_sum += float((hi_low - lo_low).sum().item())
                    gate_high_width_sum += float((hi_high - lo_high).sum().item())

                pred_grounder_cpu = None
                if self._has_puzzle_network():
                    if self.grounder.shared_module is not None:
                        gp = self.grounder.compute_puzzle_prob_shared(grid_img_eval)
                    else:
                        gp = self.grounder.forward_shortcut(
                            "valid_puzzle", batch["grid_image"].to(self.device)
                        ).squeeze(-1)
                    # Shortcut outputs are trained against dual_loss_to_target
                    # (dual space). Convert to a degenerate bound score q
                    # so that we can apply the same decision threshold as the
                    # Reasoner.
                    a = float(self.config.alpha)
                    q = self._shortcut_q_from_p(gp)
                    pred_puzzle_grounder = (q > self.config.puzzle_decision_threshold).long()
                    grounder_puzzle_correct += (
                        pred_puzzle_grounder == puzzle_labels
                    ).sum().item()
                    pred_grounder_cpu = pred_puzzle_grounder.detach().cpu()
                total_puzzles += bs

                if need_diag and accum is not None:
                    pl = puzzle_labels.detach().cpu()
                    pr = pred_puzzle_reasoner.detach().cpu()
                    sc = puzzle_score.detach().cpu()
                    lo = scores["puzzle"][:, 0].detach().cpu()
                    hi = scores["puzzle"][:, 1].detach().cpu()
                    accum.update_batch(pl, pr, sc, lo, hi, pred_grounder_cpu)

                    if jsonl_fp is not None:
                        rows: List[dict] = []
                        for i in range(bs):
                            row = {
                                "variant": diag_variant or None,
                                "digit_source": digit_source,
                                "coupling": coupling,
                                "stage": stage,
                                "sample_index": sample_offset + i,
                                "label": int(pl[i].item()),
                                "pred_reasoner": int(pr[i].item()),
                                "score": float(sc[i].item()),
                                "lower": float(lo[i].item()),
                                "upper": float(hi[i].item()),
                            }
                            if pred_grounder_cpu is not None:
                                row["pred_grounder"] = int(
                                    pred_grounder_cpu[i].item()
                                )
                            rows.append(row)
                        append_puzzle_jsonl_batch(jsonl_fp, rows, flush=True)
                sample_offset += bs
        finally:
            if jsonl_fp is not None:
                jsonl_fp.close()

        reasoner_puzzle_acc = reasoner_puzzle_correct / max(total_puzzles, 1)
        grounder_puzzle_acc = grounder_puzzle_correct / max(total_puzzles, 1)

        if digit_source == "network" and logits_chunks:
            logits_all = torch.cat(logits_chunks)
            labels_all = torch.cat(labels_chunks)
            t_nll = eval_T if eval_T is not None and eval_T > 0 else 1.0
            probs_all = F.softmax(logits_all / t_nll, dim=-1)
            digit_ece = multiclass_ece_torch(
                probs_all, labels_all, n_bins=15
            ).item()
            digit_nll = mean_nll_torch(logits_all, labels_all, t_nll).item()
        else:
            digit_ece = float("nan")
            digit_nll = float("nan")

        metrics = {
            "digit_accuracy": digit_correct / max(digit_total, 1),
            "row_accuracy": row_correct / max(total_groups, 1),
            "col_accuracy": col_correct / max(total_groups, 1),
            "box_accuracy": box_correct / max(total_groups, 1),
            **(
                {
                    "grounder_row_accuracy": grounder_row_correct / max(total_groups, 1),
                    "grounder_col_accuracy": grounder_col_correct / max(total_groups, 1),
                    "grounder_box_accuracy": grounder_box_correct / max(total_groups, 1),
                    # Mean group shortcut accuracy — primary Stage 3 convergence metric.
                    "grounder_group_accuracy_mean": (
                        grounder_row_correct + grounder_col_correct + grounder_box_correct
                    ) / (3 * max(total_groups, 1)),
                }
                if self._has_shortcut_networks()
                else {}
            ),
            "reasoner_row_lower_mean": row_lower_sum / max(total_groups, 1),
            "reasoner_row_upper_mean": row_upper_sum / max(total_groups, 1),
            "reasoner_col_lower_mean": col_lower_sum / max(total_groups, 1),
            "reasoner_col_upper_mean": col_upper_sum / max(total_groups, 1),
            "reasoner_box_lower_mean": box_lower_sum / max(total_groups, 1),
            "reasoner_box_upper_mean": box_upper_sum / max(total_groups, 1),
            # Keep puzzle_accuracy as Reasoner headline metric for compatibility.
            "puzzle_accuracy": reasoner_puzzle_acc,
            "reasoner_puzzle_accuracy": reasoner_puzzle_acc,
            "grounder_puzzle_accuracy": grounder_puzzle_acc,
            "reasoner_puzzle_score_mean": puzzle_score_sum / max(total_puzzles, 1),
            "reasoner_puzzle_lower_mean": puzzle_lower_sum / max(total_puzzles, 1),
            "reasoner_puzzle_upper_mean": puzzle_upper_sum / max(total_puzzles, 1),
            "reasoner_puzzle_width_mean": puzzle_width_sum / max(total_puzzles, 1),
            "digit_ece": digit_ece,
            "digit_nll": digit_nll,
        }

        if do_gate_cohorts:
            metrics.update(
                {
                    "gate_cohort_low_frac": gate_low_total / max(total_puzzles, 1),
                    "gate_cohort_high_frac": gate_high_total
                    / max(total_puzzles, 1),
                    "gate_cohort_low_puzzle_accuracy": gate_low_correct
                    / max(gate_low_total, 1),
                    "gate_cohort_high_puzzle_accuracy": gate_high_correct
                    / max(gate_high_total, 1),
                    "gate_cohort_low_gate_mean": gate_low_gate_sum
                    / max(gate_low_total, 1),
                    "gate_cohort_high_gate_mean": gate_high_gate_sum
                    / max(gate_high_total, 1),
                    "gate_cohort_low_mean_conf": gate_low_conf_sum
                    / max(gate_low_total, 1),
                    "gate_cohort_high_mean_conf": gate_high_conf_sum
                    / max(gate_high_total, 1),
                    "reasoner_puzzle_lower_mean_low": gate_low_lower_sum
                    / max(gate_low_total, 1),
                    "reasoner_puzzle_upper_mean_low": gate_low_upper_sum
                    / max(gate_low_total, 1),
                    "reasoner_puzzle_width_mean_low": gate_low_width_sum
                    / max(gate_low_total, 1),
                    "reasoner_puzzle_lower_mean_high": gate_high_lower_sum
                    / max(gate_high_total, 1),
                    "reasoner_puzzle_upper_mean_high": gate_high_upper_sum
                    / max(gate_high_total, 1),
                    "reasoner_puzzle_width_mean_high": gate_high_width_sum
                    / max(gate_high_total, 1),
                    "reasoner_puzzle_score_mean_low": gate_low_score_sum
                    / max(gate_low_total, 1),
                    "reasoner_puzzle_score_mean_high": gate_high_score_sum
                    / max(gate_high_total, 1),
                }
            )

        if self.config.benchmark_log_dir and last_scores is not None:
            self.tracker.log_reasoner_bounds(last_scores, stage)
        for d in range(nd):
            metrics[f"digit_{d}_accuracy"] = (
                per_class_correct[d] / max(per_class_total[d], 1)
            )

        if accum is not None and puzzle_diag_summary_json:
            write_puzzle_diag_summary(
                puzzle_diag_summary_json,
                {
                    "variant": diag_variant or None,
                    "digit_source": digit_source,
                    "coupling": coupling,
                    "stage": stage,
                    "metrics": metrics,
                    "puzzle_diag": accum.to_dict(),
                },
            )

        digit_nn.train()
        self.reasoner.train()
        return metrics

    @torch.no_grad()
    def evaluate_shortcut_calibration(self, loader: DataLoader) -> Dict[str, float]:
        """Measure how well Grounder shortcut heads predict ground-truth group validity.

        Distinct from evaluate_all's row/col/box accuracy, which scores the Reasoner's
        structural interval outputs. This method scores the Grounder's shortcut NNs
        (valid_row, valid_col, valid_box) directly against GT group labels derived
        from cell labels in the dataset.

        Reported per group type:
          shortcut_{row,col,box}_accuracy   — threshold at 0.5 vs GT
          shortcut_{row,col,box}_mean_valid — mean output when GT=1
          shortcut_{row,col,box}_mean_invalid — mean output when GT=0
          shortcut_{row,col,box}_pearson_r  — Pearson r with GT label
        """
        if not self._has_shortcut_networks():
            return {}

        ps = self.config.puzzle_size
        row_outs: List[torch.Tensor] = []
        row_lbls: List[torch.Tensor] = []
        col_outs: List[torch.Tensor] = []
        col_lbls: List[torch.Tensor] = []
        box_outs: List[torch.Tensor] = []
        box_lbls: List[torch.Tensor] = []

        for batch in loader:
            row_imgs = batch["row_images"].to(self.device)   # (B, ps, C, H, W)
            col_imgs = batch["col_images"].to(self.device)
            box_imgs = batch["box_images"].to(self.device)
            row_valid = batch["row_valid"].float()            # (B, ps)
            col_valid = batch["col_valid"].float()
            box_valid = batch["box_valid"].float()
            grid_img_cal = batch["grid_image"].to(self.device) if self.grounder.shared_module is not None else None

            if self.grounder.shared_module is not None:
                grp_probs = self.grounder.compute_all_group_probs_shared(grid_img_cal)
                for k in range(ps):
                    row_outs.append(grp_probs[f"row_{k}"].cpu())
                    row_lbls.append(row_valid[:, k])
                    col_outs.append(grp_probs[f"col_{k}"].cpu())
                    col_lbls.append(col_valid[:, k])
                    box_outs.append(grp_probs[f"box_{k}"].cpu())
                    box_lbls.append(box_valid[:, k])
            else:
                for k in range(ps):
                    row_outs.append(
                        self.grounder.forward_shortcut("valid_row", row_imgs[:, k]).squeeze(-1).cpu()
                    )
                    row_lbls.append(row_valid[:, k])
                    col_outs.append(
                        self.grounder.forward_shortcut("valid_col", col_imgs[:, k]).squeeze(-1).cpu()
                    )
                    col_lbls.append(col_valid[:, k])
                    box_outs.append(
                        self.grounder.forward_shortcut("valid_box", box_imgs[:, k]).squeeze(-1).cpu()
                    )
                    box_lbls.append(box_valid[:, k])

        def _stats(outs: List[torch.Tensor], lbls: List[torch.Tensor]) -> Dict[str, float]:
            o = torch.cat(outs)
            l = torch.cat(lbls)
            acc = ((o > 0.5).float() == l).float().mean().item()
            mean_valid = o[l == 1].mean().item() if (l == 1).any() else float("nan")
            mean_invalid = o[l == 0].mean().item() if (l == 0).any() else float("nan")
            stacked = torch.stack([o, l])
            r = float(torch.corrcoef(stacked)[0, 1].item())
            if r != r:  # nan guard when std==0
                r = 0.0
            return {
                "accuracy": acc,
                "mean_valid": mean_valid,
                "mean_invalid": mean_invalid,
                "pearson_r": r,
            }

        row_s = _stats(row_outs, row_lbls)
        col_s = _stats(col_outs, col_lbls)
        box_s = _stats(box_outs, box_lbls)

        return {
            **{f"shortcut_row_{k}": v for k, v in row_s.items()},
            **{f"shortcut_col_{k}": v for k, v in col_s.items()},
            **{f"shortcut_box_{k}": v for k, v in box_s.items()},
        }

    def run_puzzle_experiment_bundle(self) -> str:
        """Full test-set passes with ablations; all logging to disk under a new subdir.

        Returns the run directory path.
        """
        from datetime import datetime, timezone

        base = Path(self.config.puzzle_experiment_dir)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = base / stamp
        run_dir.mkdir(parents=True, exist_ok=True)

        variants = [
            ("full", "network", "full"),
            ("neutral_coupling", "network", "none"),
            ("group_only", "network", "group_only"),
            ("puzzle_only", "network", "puzzle_only"),
            ("oracle_full", "oracle", "full"),
        ]
        manifest: Dict[str, Any] = {
            "run_dir": str(run_dir.resolve()),
            "variants": [],
        }
        for name, dig, coup in variants:
            jpath = run_dir / f"{name}.jsonl"
            spath = run_dir / f"{name}_summary.json"
            m = self.evaluate_all(
                self.test_loader,
                stage=0,
                digit_source=dig,
                coupling=coup,
                puzzle_per_sample_jsonl=str(jpath),
                puzzle_diag_summary_json=str(spath),
                diag_variant=name,
            )
            manifest["variants"].append(
                {
                    "name": name,
                    "digit_source": dig,
                    "coupling": coup,
                    "metrics": m,
                    "per_sample_jsonl": str(jpath.resolve()),
                    "summary_json": str(spath.resolve()),
                }
            )

        cfg_path = run_dir / "config_snapshot.json"
        from dataclasses import asdict

        cfg_path.write_text(
            json.dumps(asdict(self.config), default=str, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_path = run_dir / "experiment_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        resolved = str(run_dir.resolve())
        self.last_puzzle_experiment_run_dir = resolved
        print(f"Puzzle experiment bundle: {run_dir}")
        return resolved

    @torch.no_grad()
    def _collect_reasoner_bounds_teacher(
        self, batch: dict
    ) -> Dict[str, torch.Tensor]:
        """Structural teacher for Stage 3: neutral shortcuts -> fusion == structural."""
        digit_probs = self._get_digit_probs_from_batch(batch)
        scores = self.reasoner.get_all_bounds(
            digit_probs, shortcut_bounds=None, puzzle_shortcut_bounds=None
        )
        return {name: bounds.detach() for name, bounds in scores.items()}

    @torch.no_grad()
    def _collect_reasoner_bounds_coupled(
        self,
        batch: dict,
        *,
        puzzle_shortcut_as_evidence: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Coupled Reasoner (digits + shortcut NNs) for Stage 5 targets."""
        digit_probs = self._get_digit_probs_from_batch(batch)
        sb = self._shortcut_bounds_from_batch(batch, grad=False)
        puzzle_sb = None
        if puzzle_shortcut_as_evidence and self._has_puzzle_network():
            puzzle_sb = self._puzzle_shortcut_bounds_from_batch(
                batch, grad=False
            )
        scores = self.reasoner.get_all_bounds(
            digit_probs, shortcut_bounds=sb, puzzle_shortcut_bounds=puzzle_sb
        )
        return {name: bounds.detach() for name, bounds in scores.items()}

    @torch.no_grad()
    def _collect_reasoner_bounds_digits_only(self, batch: dict) -> Dict[str, torch.Tensor]:
        """Reasoner bounds from digits only (no shortcut evidence)."""
        digit_probs = self._get_digit_probs_from_batch(batch)
        scores = self.reasoner.get_all_bounds(
            digit_probs, shortcut_bounds=None, puzzle_shortcut_bounds=None
        )
        return {name: bounds.detach() for name, bounds in scores.items()}

    @torch.no_grad()
    def _collect_reasoner_bounds_for_stage5(self, batch: dict) -> Dict[str, torch.Tensor]:
        mode = (self.config.stage5_teacher or "digits_only").strip()
        if mode == "digits_only":
            return self._collect_reasoner_bounds_digits_only(batch)
        if mode == "structural_with_group_shortcuts":
            return self._collect_reasoner_bounds_coupled(
                batch, puzzle_shortcut_as_evidence=False
            )
        if mode == "full_coupled":
            return self._collect_reasoner_bounds_coupled(
                batch, puzzle_shortcut_as_evidence=True
            )
        if mode == "ground_truth_puzzle_label":
            # Group shortcut losses still use digits-only Reasoner bounds.
            # The puzzle head uses GT labels directly (passed separately).
            return self._collect_reasoner_bounds_digits_only(batch)
        raise ValueError(
            f"Unknown stage5_teacher={mode!r}; expected "
            "digits_only|structural_with_group_shortcuts|full_coupled|ground_truth_puzzle_label"
        )

    @torch.no_grad()
    def _group_teacher_separability_metrics(self) -> Dict[str, float]:
        """Separability of the Reasoner's structural group bounds as Stage 3 teacher targets.

        For each group type (row/col/box): converts Reasoner structural interval bounds
        to dual-space targets (same transformation as Stage 3 MSE loss) then measures
        mean target for valid vs invalid groups and Cohen's d.
        High gap / d means the Reasoner produces discriminative group-level teacher signals.
        """
        a = float(self.config.alpha)
        b = float(self.config.beta)
        ps = self.config.puzzle_size

        row_v: List[torch.Tensor] = []
        row_i: List[torch.Tensor] = []
        col_v: List[torch.Tensor] = []
        col_i: List[torch.Tensor] = []
        box_v: List[torch.Tensor] = []
        box_i: List[torch.Tensor] = []

        for batch in self.valid_loader:
            rb = self._collect_reasoner_bounds_teacher(batch)
            row_valid = batch["row_valid"]
            col_valid = batch["col_valid"]
            box_valid = batch["box_valid"]

            for k in range(ps):
                for bounds, v_labels, v_list, i_list in (
                    (rb[f"row_{k}"], row_valid[:, k], row_v, row_i),
                    (rb[f"col_{k}"], col_valid[:, k], col_v, col_i),
                    (rb[f"box_{k}"], box_valid[:, k], box_v, box_i),
                ):
                    target = self.grounder.dual_loss_to_target(
                        bounds[:, 0].cpu(), bounds[:, 1].cpu(), a, b
                    )
                    vm = v_labels == 1
                    im = v_labels == 0
                    if vm.any():
                        v_list.append(target[vm])
                    if im.any():
                        i_list.append(target[im])

        def _sep(v_list: List[torch.Tensor], i_list: List[torch.Tensor], prefix: str) -> Dict[str, float]:
            if not v_list or not i_list:
                return {}
            v = torch.cat(v_list)
            i = torch.cat(i_list)
            mv, mi = float(v.mean()), float(i.mean())
            sv = float(v.std(unbiased=False).item()) + 1e-8
            si = float(i.std(unbiased=False).item()) + 1e-8
            nv, ni = v.numel(), i.numel()
            pooled = (((nv - 1) * sv ** 2 + (ni - 1) * si ** 2) / max(nv + ni - 2, 1)) ** 0.5
            return {
                f"{prefix}_mean_valid": mv,
                f"{prefix}_mean_invalid": mi,
                f"{prefix}_gap": mv - mi,
                f"{prefix}_cohen_d": (mv - mi) / (pooled + 1e-8),
            }

        result: Dict[str, float] = {}
        result.update(_sep(row_v, row_i, "group_teacher_row"))
        result.update(_sep(col_v, col_i, "group_teacher_col"))
        result.update(_sep(box_v, box_i, "group_teacher_box"))
        return result

    @torch.no_grad()
    def _stage5_teacher_diagnostic_metrics(self) -> Dict[str, float]:
        """Separability of puzzle teacher target (dual space) on valid split."""
        a = float(self.config.alpha)
        b = float(self.config.beta)
        vals_v: List[torch.Tensor] = []
        vals_i: List[torch.Tensor] = []
        for batch in self.valid_loader:
            pl = batch["puzzle_label"].to(self.device)
            rb = self._collect_reasoner_bounds_for_stage5(batch)
            bounds = rb["puzzle"]
            target = self.grounder.dual_loss_to_target(
                bounds[:, 0], bounds[:, 1], a, b
            )
            m1 = pl == 1
            m0 = pl == 0
            if m1.any():
                vals_v.append(target[m1].detach())
            if m0.any():
                vals_i.append(target[m0].detach())
        if not vals_v or not vals_i:
            return {
                "teacher_target_mean_valid": float("nan"),
                "teacher_target_mean_invalid": float("nan"),
                "teacher_target_gap_valid_minus_invalid": float("nan"),
            }
        v = torch.cat(vals_v)
        inv = torch.cat(vals_i)
        mv = float(v.mean().item())
        mi = float(inv.mean().item())
        sv = float(v.std(unbiased=False).item() + 1e-8)
        si = float(inv.std(unbiased=False).item() + 1e-8)
        pooled = (
            ((v.numel() - 1) * sv**2 + (inv.numel() - 1) * si**2)
            / max(v.numel() + inv.numel() - 2, 1)
        ) ** 0.5
        cohen_d = (mv - mi) / (pooled + 1e-8)
        return {
            "teacher_target_mean_valid": mv,
            "teacher_target_mean_invalid": mi,
            "teacher_target_gap_valid_minus_invalid": mv - mi,
            "teacher_target_cohen_d": float(cohen_d),
        }

    # ------------------------------------------------------------------
    # Stage 1: Grounder digit bootstrap
    # ------------------------------------------------------------------

    def _compute_digit_loss_masked(
        self, batch: dict
    ) -> Optional[torch.Tensor]:
        """Top-down digit CE with per-cell mask. Returns None if no masked cells in batch.

        Used in Stage 1 / Stage 0 when ``data_policy.paradigm == 'top_down'`` and in
        the P5-0 joint loop. Only cells flagged in ``batch['cell_mask']`` contribute
        to the cross-entropy. Shared-backbone path is the only branch needed for
        Phase 5 (Arch-III).
        """
        if "cell_mask" not in batch:
            return None
        labels = batch["cell_labels"].to(self.device)
        mask = batch["cell_mask"].to(self.device).bool()
        if self.grounder.shared_module is None:
            # Fall back to the unmasked path for legacy independent-NN configs.
            return None
        grid_img = batch["grid_image"].to(self.device)
        logits_all = self.grounder.shared_module.forward_digit_logits(grid_img)
        B, N, nd = logits_all.shape
        flat_logits = logits_all.reshape(B * N, nd)
        flat_labels = labels.reshape(B * N).long()
        flat_mask = mask.reshape(B * N)
        n_kept = int(flat_mask.sum().item())
        if n_kept == 0:
            return None
        return F.cross_entropy(flat_logits[flat_mask], flat_labels[flat_mask])

    def stage1_digit_bootstrap(self) -> None:
        if getattr(self, "_stage0_paradigm", "ground_up") == "top_down":
            print("\n=== Stage 0 (top-down): Grounder Digit Anchor (stratified per-class) ===")
        else:
            print("\n=== Stage 1: Grounder Digit Bootstrap (10% subset) ===")
        self.grounder.unfreeze_all()
        # P5-2: re-apply transfer freezes — unfreeze_all() just clobbered them.
        self._apply_transfer_freezes()
        _stage1_base_lr = self._stage_base_lr(self.config.learning_rate, 1)
        optimizer = self._build_curriculum_optimizer(
            self.grounder.get_trainable_parameters(), _stage1_base_lr, stage=1,
        )

        patience = self._make_patience(1)
        for epoch in range(self.config.max_epochs_per_stage):
            self._apply_stage_lr(optimizer, _stage1_base_lr, epoch + 1, self.config.max_epochs_per_stage)
            epoch_losses = []
            for batch in self.bootstrap_loader:
                imgs = batch["cell_images"].to(self.device)
                labels = batch["cell_labels"].to(self.device)

                masked = self._compute_digit_loss_masked(batch)
                if masked is not None:
                    loss = masked
                elif self.grounder.shared_module is not None:
                    grid_img = batch["grid_image"].to(self.device)
                    loss, metrics = self.grounder.compute_stage1_loss_shared(grid_img, labels)
                else:
                    loss, metrics = self.grounder.compute_stage1_loss(imgs, labels)
                optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in optimizer.param_groups for p in g["params"]],
                        self.config.grad_clip,
                    )
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            self.tracker.log({"loss": avg_loss}, stage=1, epoch=epoch)

            eval_m = self.evaluate_all(self.test_loader, stage=1)
            self.tracker.log_eval(eval_m, stage=1)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                    f"digit_acc={eval_m['digit_accuracy']:.4f}"
                )

            if self._convergence_check(1, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        self.grounder.freeze_all()
        eval_m = self.evaluate_all(self.test_loader, stage=1)
        self.tracker.log_eval(eval_m, stage=1)
        self._log_helix_health(stage=1, eval_m=eval_m)
        print(f"  Stage 1 complete. digit_acc={eval_m['digit_accuracy']:.4f}")

    # ------------------------------------------------------------------
    # Stage 2: Reasoner (neutral shortcuts = structural-only)
    # ------------------------------------------------------------------

    def stage2_reasoner_training(self) -> None:
        print("\n=== Stage 2: Reasoner Training (puzzle label; structural path) ===")
        digit_nn = self.grounder.registry["digit"].network
        digit_nn.eval()
        self.grounder.freeze_all()
        width_alarm_state: List[WidthAlarmState] = [WidthAlarmState()]

        if not self.config.stage2_reasoner_train:
            # Idea 2 Option 1: structural inference only (no reasoner optimization steps).
            for p in self.reasoner.parameters():
                p.requires_grad = False
            self.reasoner.eval()
            eval_m = self.evaluate_all(self.test_loader, stage=2)
            self.tracker.log_eval(eval_m, stage=2)
            self._handle_stage2_width_eval_alarm(width_alarm_state, eval_m, epoch=0)
            print(
                "  Stage 2 complete (reasoner training skipped; structural-only). "
                f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}"
            )
            return

        for p in self.reasoner.parameters():
            p.requires_grad = True
        self.reasoner.train()

        _stage2_base_lr = self._stage_base_lr(self.config.reasoner_lr, 2)
        optimizer = self._build_curriculum_optimizer(
            self.reasoner.parameters(), _stage2_base_lr, stage=2,
        )

        patience = self._make_patience(2)
        stage2_last_epoch = -1
        for epoch in range(self.config.max_epochs_per_stage):
            self._apply_stage_lr(optimizer, _stage2_base_lr, epoch + 1, self.config.max_epochs_per_stage)
            stage2_last_epoch = epoch
            epoch_losses = []
            for batch in self.train_loader:
                puzzle_labels = batch["puzzle_label"].to(self.device)

                with torch.no_grad():
                    digit_probs = self._get_digit_probs_from_batch(batch)

                loss, metrics = self.reasoner.compute_training_loss(
                    digit_probs, puzzle_labels, shortcut_bounds=None
                )
                optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in optimizer.param_groups for p in g["params"]],
                        self.config.grad_clip,
                    )
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            self.tracker.log({"loss": avg_loss, **metrics}, stage=2, epoch=epoch)

            eval_m = self.evaluate_all(self.test_loader, stage=2)
            self.tracker.log_eval(eval_m, stage=2)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                    f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                    f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}, "
                    f"row_acc={eval_m['row_accuracy']:.4f}"
                )
                if self._handle_stage2_width_eval_alarm(
                    width_alarm_state, eval_m, epoch=epoch
                ):
                    break

            if self._convergence_check(2, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        for p in self.reasoner.parameters():
            p.requires_grad = False
        self.reasoner.eval()
        eval_m = self.evaluate_all(self.test_loader, stage=2)
        self.tracker.log_eval(eval_m, stage=2)
        self._log_helix_health(stage=2, eval_m=eval_m)
        self._handle_stage2_width_eval_alarm(
            width_alarm_state,
            eval_m,
            epoch=max(0, stage2_last_epoch),
        )
        print(
            "  Stage 2 complete. "
            f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
            f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}"
        )

    # ------------------------------------------------------------------
    # Stage 3: Grounder shortcut training (MSE vs structural teacher)
    # ------------------------------------------------------------------

    def stage3_shortcut_grounding(self) -> None:
        print("\n=== Stage 3: Grounder Shortcut Training (align to Reasoner) ===")
        if not self._has_shortcut_networks():
            self.grounder.add_shortcut_networks()

        group_sep = self._group_teacher_separability_metrics()
        if group_sep:
            self.tracker.log_eval(group_sep, stage=3)
            print(
                f"  Group teacher separability (Reasoner->Grounder): "
                f"row gap={group_sep.get('group_teacher_row_gap', float('nan')):.3f} d={group_sep.get('group_teacher_row_cohen_d', float('nan')):.2f} | "
                f"col gap={group_sep.get('group_teacher_col_gap', float('nan')):.3f} d={group_sep.get('group_teacher_col_cohen_d', float('nan')):.2f} | "
                f"box gap={group_sep.get('group_teacher_box_gap', float('nan')):.3f} d={group_sep.get('group_teacher_box_cohen_d', float('nan')):.2f}"
            )

        self.grounder.unfreeze_all()

        for p in self.reasoner.parameters():
            p.requires_grad = False
        self.reasoner.eval()

        _stage3_base_lr = self._stage_base_lr(self.config.learning_rate, 3)
        optimizer = self._build_curriculum_optimizer(
            self.grounder.get_trainable_parameters(), _stage3_base_lr, stage=3,
        )

        patience = self._make_patience(3)
        for epoch in range(self.config.max_epochs_per_stage):
            self._apply_stage_lr(optimizer, _stage3_base_lr, epoch + 1, self.config.max_epochs_per_stage)
            epoch_losses = []
            for batch in self.train_loader:
                imgs = batch["cell_images"].to(self.device)
                labels = batch["cell_labels"].to(self.device)
                row_imgs = batch["row_images"].to(self.device)
                col_imgs = batch["col_images"].to(self.device)
                box_imgs = batch["box_images"].to(self.device)

                reasoner_bounds = self._collect_reasoner_bounds_teacher(batch)

                if self.grounder.shared_module is not None:
                    grid_img = batch["grid_image"].to(self.device)
                    loss, metrics = self.grounder.compute_stage3_loss_shared(
                        grid_img, labels, reasoner_bounds
                    )
                else:
                    loss, metrics = self.grounder.compute_stage3_loss(
                        imgs, labels, row_imgs, col_imgs, box_imgs, reasoner_bounds
                    )
                optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in optimizer.param_groups for p in g["params"]],
                        self.config.grad_clip,
                    )
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            self.tracker.log({"loss": avg_loss}, stage=3, epoch=epoch)

            eval_m = self.evaluate_all(self.test_loader, stage=3)
            self.tracker.log_eval(eval_m, stage=3)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                    f"digit_acc={eval_m['digit_accuracy']:.4f}, "
                    f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                    f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}"
                )

            if self._convergence_check(3, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        self.grounder.freeze_all()
        eval_m = self.evaluate_all(self.test_loader, stage=3)
        self.tracker.log_eval(eval_m, stage=3)
        self._log_helix_health(stage=3, eval_m=eval_m)

        calib_m = self.evaluate_shortcut_calibration(self.test_loader)
        if calib_m:
            self.tracker.log_eval(calib_m, stage=3)
            print(
                f"  Shortcut calibration (Stage 3 exit): "
                f"row_acc={calib_m['shortcut_row_accuracy']:.4f} r={calib_m['shortcut_row_pearson_r']:.3f} | "
                f"col_acc={calib_m['shortcut_col_accuracy']:.4f} r={calib_m['shortcut_col_pearson_r']:.3f} | "
                f"box_acc={calib_m['shortcut_box_accuracy']:.4f} r={calib_m['shortcut_box_pearson_r']:.3f}"
            )

        _g = lambda k: f"{eval_m[k]:.4f}" if k in eval_m else "n/a"
        print(
            "  Stage 3 complete. "
            f"digit_acc={eval_m['digit_accuracy']:.4f}, "
            f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
            f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}\n"
            f"  Group acc  row: R={eval_m['row_accuracy']:.3f} G={_g('grounder_row_accuracy')} | "
            f"col: R={eval_m['col_accuracy']:.3f} G={_g('grounder_col_accuracy')} | "
            f"box: R={eval_m['box_accuracy']:.3f} G={_g('grounder_box_accuracy')}"
        )

    # ------------------------------------------------------------------
    # Stage 4: Reasoner with Grounder shortcut coupling (frozen Grounder)
    # ------------------------------------------------------------------

    def stage4_reasoner_coupled_training(self) -> None:
        print("\n=== Stage 4: Reasoner Training (structural + shortcut coupling) ===")
        if self.config.reasoner_training_neutral_shortcuts:
            print(
                "  Reasoner training uses neutral shortcut slots "
                "(shortcut_bounds=None; structural fusion like Stage 2)."
            )
        self.grounder.freeze_all()
        digit_nn = self.grounder.registry["digit"].network
        digit_nn.eval()

        loss_mode = (self.config.stage4_reasoner_loss_mode or "puzzle_label").strip()
        if loss_mode == "distill_from_grounder":
            print("  Stage 4 mode: distill_from_grounder (no puzzle_label loss)")

            for p in self.reasoner.parameters():
                p.requires_grad = False
            for p in self.reasoner.fusion_gates.parameters():
                p.requires_grad = True

            self.reasoner.train()
            _stage4a_base_lr = self._stage_base_lr(self.config.reasoner_lr, 4)
            optimizer = self._build_curriculum_optimizer(
                self.reasoner.fusion_gates.parameters(), _stage4a_base_lr, stage=4,
            )

            patience = self._make_patience(4)
            for epoch in range(self.config.max_epochs_per_stage):
                self._apply_stage_lr(optimizer, _stage4a_base_lr, epoch + 1, self.config.max_epochs_per_stage)
                epoch_losses = []
                cscale = self._coupling_schedule_strength(4, epoch)
                for batch in self.train_loader:
                    with torch.no_grad():
                        digit_probs = self._get_digit_probs_from_batch(batch)
                        gate_probs = (
                            digit_probs
                            if self.config.coupling_confidence_gating
                            else None
                        )
                        sb = self._shortcut_bounds_from_batch(
                            batch,
                            grad=False,
                            coupling_scale=cscale,
                            digit_probs_for_gate=gate_probs,
                        )

                        # Neutral puzzle evidence target: [1,1].
                        ref_b = sb["row_0"]
                        puzzle_sb_target = torch.ones(
                            ref_b.shape[0],
                            2,
                            device=self.device,
                            dtype=ref_b.dtype,
                        )

                    loss, metrics = (
                        self._reasoner_distill_loss_from_grounder_evidence(
                            digit_probs=digit_probs,
                            shortcut_bounds=sb,
                            puzzle_shortcut_bounds_forward=None,
                            target_group_bounds=sb,
                            puzzle_shortcut_bounds_target=puzzle_sb_target,
                            include_puzzle_loss=True,
                        )
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    if self.config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for g in optimizer.param_groups for p in g["params"]],
                            self.config.grad_clip,
                        )
                    optimizer.step()
                    epoch_losses.append(loss.item())

                avg_loss = sum(epoch_losses) / len(epoch_losses)
                batch_var = (
                    statistics.pvariance(epoch_losses)
                    if len(epoch_losses) > 1
                    else 0.0
                )
                self.tracker.log(
                    {"loss": avg_loss, "epoch_batch_loss_variance": batch_var, **metrics},
                    stage=4,
                    epoch=epoch,
                )

                eval_m = self.evaluate_all(self.test_loader, stage=4)
                self.tracker.log_eval(eval_m, stage=4)
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(
                        f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                        f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                        f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}, "
                        f"row_acc={eval_m['row_accuracy']:.4f}"
                    )

                if self._convergence_check(4, patience, eval_m, epoch):
                    break

            self._restore_best(patience)
            for p in self.reasoner.parameters():
                p.requires_grad = False
            self.reasoner.eval()
            eval_m = self.evaluate_all(self.test_loader, stage=4)
            self.tracker.log_eval(eval_m, stage=4)
            _g = lambda k: f"{eval_m[k]:.3f}" if k in eval_m else "n/a"
            print(
                "  Stage 4 complete (distill). "
                f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}\n"
                f"  Group acc  row: R={eval_m['row_accuracy']:.3f} G={_g('grounder_row_accuracy')} | "
                f"col: R={eval_m['col_accuracy']:.3f} G={_g('grounder_col_accuracy')} | "
                f"box: R={eval_m['box_accuracy']:.3f} G={_g('grounder_box_accuracy')}"
            )
            return

        # Default: original supervised reasoner training on puzzle_label.
        for p in self.reasoner.parameters():
            p.requires_grad = True
        self.reasoner.train()

        _stage4b_base_lr = self._stage_base_lr(self.config.reasoner_lr, 4)
        optimizer = self._build_curriculum_optimizer(
            self.reasoner.parameters(), _stage4b_base_lr, stage=4,
        )

        patience = self._make_patience(4)
        for epoch in range(self.config.max_epochs_per_stage):
            self._apply_stage_lr(optimizer, _stage4b_base_lr, epoch + 1, self.config.max_epochs_per_stage)
            epoch_losses = []
            cscale = self._coupling_schedule_strength(4, epoch)
            for batch in self.train_loader:
                puzzle_labels = batch["puzzle_label"].to(self.device)

                with torch.no_grad():
                    digit_probs = self._get_digit_probs_from_batch(batch)
                    gate_probs = (
                        digit_probs if self.config.coupling_confidence_gating else None
                    )
                    if self.config.reasoner_training_neutral_shortcuts:
                        sb = None
                    else:
                        sb = self._shortcut_bounds_from_batch(
                            batch,
                            grad=False,
                            coupling_scale=cscale,
                            digit_probs_for_gate=gate_probs,
                        )

                loss, metrics = self.reasoner.compute_training_loss(
                    digit_probs,
                    puzzle_labels,
                    shortcut_bounds=sb,
                    puzzle_shortcut_bounds=None,
                )
                optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in optimizer.param_groups for p in g["params"]],
                        self.config.grad_clip,
                    )
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            batch_var = (
                statistics.pvariance(epoch_losses) if len(epoch_losses) > 1 else 0.0
            )
            self.tracker.log(
                {"loss": avg_loss, "epoch_batch_loss_variance": batch_var, **metrics},
                stage=4,
                epoch=epoch,
            )

            eval_m = self.evaluate_all(self.test_loader, stage=4)
            self.tracker.log_eval(eval_m, stage=4)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                    f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                    f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}, "
                    f"row_acc={eval_m['row_accuracy']:.4f}"
                )

            if self._convergence_check(4, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        for p in self.reasoner.parameters():
            p.requires_grad = False
        self.reasoner.eval()
        eval_m = self.evaluate_all(self.test_loader, stage=4)
        self.tracker.log_eval(eval_m, stage=4)
        self._log_helix_health(stage=4, eval_m=eval_m)

        calib_m = self.evaluate_shortcut_calibration(self.test_loader)
        if calib_m:
            self.tracker.log_eval(calib_m, stage=4)
            print(
                f"  Shortcut calibration (Stage 4 exit): "
                f"row_acc={calib_m['shortcut_row_accuracy']:.4f} r={calib_m['shortcut_row_pearson_r']:.3f} | "
                f"col_acc={calib_m['shortcut_col_accuracy']:.4f} r={calib_m['shortcut_col_pearson_r']:.3f} | "
                f"box_acc={calib_m['shortcut_box_accuracy']:.4f} r={calib_m['shortcut_box_pearson_r']:.3f}"
            )

        _g = lambda k: f"{eval_m[k]:.3f}" if k in eval_m else "n/a"
        print(
            "  Stage 4 complete. "
            f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
            f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}\n"
            f"  Group acc  row: R={eval_m['row_accuracy']:.3f} G={_g('grounder_row_accuracy')} | "
            f"col: R={eval_m['col_accuracy']:.3f} G={_g('grounder_col_accuracy')} | "
            f"box: R={eval_m['box_accuracy']:.3f} G={_g('grounder_box_accuracy')}"
        )

    # ------------------------------------------------------------------
    # Stage 5: Grounder puzzle shortcut (coupled Reasoner targets)
    # ------------------------------------------------------------------

    def stage5_puzzle_shortcut(self) -> None:
        print(
            "\n=== Stage 5: Grounder Puzzle Shortcut "
            f"(teacher={self.config.stage5_teacher}) ==="
        )
        if "valid_puzzle" not in self.grounder.registry:
            self.grounder.add_puzzle_network()
        # Stage 5 uses a structural-only (digits-only) teacher for the puzzle
        # and shortcut targets. With this teacher, it is safe to allow
        # joint learning of digit + group shortcuts + valid_puzzle.
        self.grounder.unfreeze_all()

        for p in self.reasoner.parameters():
            p.requires_grad = False
        self.reasoner.eval()

        _stage5_base_lr = self._stage_base_lr(self.config.learning_rate, 5)
        optimizer = self._build_curriculum_optimizer(
            self.grounder.get_trainable_parameters(), _stage5_base_lr, stage=5,
        )

        use_gt_puzzle = (
            (self.config.stage5_teacher or "").strip() == "ground_truth_puzzle_label"
        )

        patience = self._make_patience(5)
        for epoch in range(self.config.max_epochs_per_stage):
            self._apply_stage_lr(optimizer, _stage5_base_lr, epoch + 1, self.config.max_epochs_per_stage)
            epoch_losses = []
            for batch in self.train_loader:
                imgs = batch["cell_images"].to(self.device)
                labels = batch["cell_labels"].to(self.device)
                row_imgs = batch["row_images"].to(self.device)
                col_imgs = batch["col_images"].to(self.device)
                box_imgs = batch["box_images"].to(self.device)
                grid_img = batch["grid_image"].to(self.device)
                puzzle_labels = batch["puzzle_label"].to(self.device)

                reasoner_bounds = self._collect_reasoner_bounds_for_stage5(batch)

                if self.grounder.shared_module is not None:
                    loss, metrics = self.grounder.compute_stage5_loss_shared(
                        grid_img,
                        labels,
                        reasoner_bounds,
                        puzzle_labels_gt=puzzle_labels if use_gt_puzzle else None,
                    )
                else:
                    loss, metrics = self.grounder.compute_stage5_loss(
                        imgs,
                        labels,
                        row_imgs,
                        col_imgs,
                        box_imgs,
                        grid_img,
                        reasoner_bounds,
                        puzzle_labels_gt=puzzle_labels if use_gt_puzzle else None,
                    )
                optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in optimizer.param_groups for p in g["params"]],
                        self.config.grad_clip,
                    )
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            diag = self._stage5_teacher_diagnostic_metrics()
            self.tracker.log({"loss": avg_loss, **diag}, stage=5, epoch=epoch)

            eval_m = self.evaluate_all(self.test_loader, stage=5)
            self.tracker.log_eval(eval_m, stage=5)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                puz_acc = eval_m.get("puzzle_accuracy", 0)
                print(
                    f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                    f"digit_acc={eval_m['digit_accuracy']:.4f}, "
                    f"reasoner_puzzle_acc={puz_acc:.4f}, "
                    f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}"
                )

            if self._convergence_check(5, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        self.grounder.freeze_all()
        eval_m = self.evaluate_all(self.test_loader, stage=5)
        self.tracker.log_eval(eval_m, stage=5)
        self._log_helix_health(stage=5, eval_m=eval_m)

        calib_m = self.evaluate_shortcut_calibration(self.test_loader)
        if calib_m:
            self.tracker.log_eval(calib_m, stage=5)
            print(
                f"  Shortcut calibration (Stage 5 exit): "
                f"row_acc={calib_m['shortcut_row_accuracy']:.4f} r={calib_m['shortcut_row_pearson_r']:.3f} | "
                f"col_acc={calib_m['shortcut_col_accuracy']:.4f} r={calib_m['shortcut_col_pearson_r']:.3f} | "
                f"box_acc={calib_m['shortcut_box_accuracy']:.4f} r={calib_m['shortcut_box_pearson_r']:.3f}"
            )

        _g = lambda k: f"{eval_m[k]:.3f}" if k in eval_m else "n/a"
        print(
            "  Stage 5 complete. "
            f"reasoner_puzzle_acc={eval_m.get('reasoner_puzzle_accuracy', 0):.4f}, "
            f"grounder_puzzle_acc={eval_m.get('grounder_puzzle_accuracy', 0):.4f}\n"
            f"  Group acc  row: R={eval_m['row_accuracy']:.3f} G={_g('grounder_row_accuracy')} | "
            f"col: R={eval_m['col_accuracy']:.3f} G={_g('grounder_col_accuracy')} | "
            f"box: R={eval_m['box_accuracy']:.3f} G={_g('grounder_box_accuracy')}"
        )

    # ------------------------------------------------------------------
    # Stage 6: Final Reasoner training with full Grounder coupling
    # ------------------------------------------------------------------

    def stage6_reasoner_final_coupled_training(self) -> None:
        print("\n=== Stage 6: Final Reasoner Training (group + puzzle coupling) ===")
        if self.config.reasoner_training_neutral_shortcuts:
            print(
                "  Reasoner training uses neutral shortcut slots "
                "(shortcut_bounds=None, puzzle_shortcut_bounds=None; structural fusion like Stage 2)."
            )
        if not self._has_shortcut_networks():
            raise RuntimeError(
                "Stage 6 requires valid_row/valid_col/valid_box shortcut networks."
            )
        if not self._has_puzzle_network():
            print("  Stage 6: no valid_puzzle network (skip_stage5=True); puzzle shortcut coupling disabled.")

        self.grounder.freeze_all()
        digit_nn = self.grounder.registry["digit"].network
        digit_nn.eval()

        loss_mode = (self.config.stage6_reasoner_loss_mode or "puzzle_label").strip()
        if loss_mode == "distill_from_grounder":
            print("  Stage 6 mode: distill_from_grounder (no puzzle_label loss)")

            for p in self.reasoner.parameters():
                p.requires_grad = False
            for p in self.reasoner.fusion_gates.parameters():
                p.requires_grad = True

            self.reasoner.train()
            _stage6a_base_lr = self._stage_base_lr(self.config.reasoner_lr, 6)
            optimizer = self._build_curriculum_optimizer(
                self.reasoner.fusion_gates.parameters(), _stage6a_base_lr, stage=6,
            )

            patience = self._make_patience(6)
            for epoch in range(self.config.max_epochs_per_stage):
                self._apply_stage_lr(optimizer, _stage6a_base_lr, epoch + 1, self.config.max_epochs_per_stage)
                epoch_losses = []
                cscale = self._coupling_schedule_strength(6, epoch)
                for batch in self.train_loader:
                    with torch.no_grad():
                        digit_probs = self._get_digit_probs_from_batch(batch)
                        gate_probs = (
                            digit_probs
                            if self.config.coupling_confidence_gating
                            else None
                        )
                        sb = self._shortcut_bounds_from_batch(
                            batch,
                            grad=False,
                            coupling_scale=cscale,
                            digit_probs_for_gate=gate_probs,
                        )
                        puzzle_sb = (
                            self._puzzle_shortcut_bounds_from_batch(
                                batch,
                                grad=False,
                                coupling_scale=cscale,
                                digit_probs_for_gate=gate_probs,
                            )
                            if self._has_puzzle_network()
                            else None
                        )

                    loss, metrics = (
                        self._reasoner_distill_loss_from_grounder_evidence(
                            digit_probs=digit_probs,
                            shortcut_bounds=sb,
                            puzzle_shortcut_bounds_forward=puzzle_sb,
                            target_group_bounds=sb,
                            puzzle_shortcut_bounds_target=puzzle_sb,
                            include_puzzle_loss=True,
                        )
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    if self.config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for g in optimizer.param_groups for p in g["params"]],
                            self.config.grad_clip,
                        )
                    optimizer.step()
                    epoch_losses.append(loss.item())

                avg_loss = sum(epoch_losses) / len(epoch_losses)
                batch_var = (
                    statistics.pvariance(epoch_losses)
                    if len(epoch_losses) > 1
                    else 0.0
                )
                self.tracker.log(
                    {
                        "loss": avg_loss,
                        "stage6_distill_epoch_batch_loss_variance": batch_var,
                        **metrics,
                    },
                    stage=6,
                    epoch=epoch,
                )

                eval_m = self.evaluate_all(self.test_loader, stage=6)
                self.tracker.log_eval(eval_m, stage=6)
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(
                        f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                        f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                        f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}, "
                        f"row_acc={eval_m['row_accuracy']:.4f}"
                    )

                if self._convergence_check(6, patience, eval_m, epoch):
                    break

            self._restore_best(patience)
            for p in self.reasoner.parameters():
                p.requires_grad = False
            self.reasoner.eval()
            eval_m = self.evaluate_all(self.test_loader, stage=6)
            self.tracker.log_eval(eval_m, stage=6)
            calib_m = self.evaluate_shortcut_calibration(self.test_loader)
            if calib_m:
                self.tracker.log_eval(calib_m, stage=6)
            _g = lambda k: f"{eval_m[k]:.3f}" if k in eval_m else "n/a"
            print(
                "  Stage 6 complete (distill). "
                f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}\n"
                f"  Group acc  row: R={eval_m['row_accuracy']:.3f} G={_g('grounder_row_accuracy')} | "
                f"col: R={eval_m['col_accuracy']:.3f} G={_g('grounder_col_accuracy')} | "
                f"box: R={eval_m['box_accuracy']:.3f} G={_g('grounder_box_accuracy')}"
            )
            return

        # Default: original supervised reasoner training on puzzle_label.
        for p in self.reasoner.parameters():
            p.requires_grad = True
        self.reasoner.train()

        _stage6b_base_lr = self._stage_base_lr(self.config.reasoner_lr, 6)
        optimizer = self._build_curriculum_optimizer(
            self.reasoner.parameters(), _stage6b_base_lr, stage=6,
        )

        patience = self._make_patience(6)
        for epoch in range(self.config.max_epochs_per_stage):
            self._apply_stage_lr(optimizer, _stage6b_base_lr, epoch + 1, self.config.max_epochs_per_stage)
            epoch_losses = []
            cscale = self._coupling_schedule_strength(6, epoch)
            for batch in self.train_loader:
                puzzle_labels = batch["puzzle_label"].to(self.device)

                with torch.no_grad():
                    digit_probs = self._get_digit_probs_from_batch(batch)
                    gate_probs = (
                        digit_probs if self.config.coupling_confidence_gating else None
                    )
                    if self.config.reasoner_training_neutral_shortcuts:
                        sb = None
                        puzzle_sb = None
                    else:
                        sb = self._shortcut_bounds_from_batch(
                            batch,
                            grad=False,
                            coupling_scale=cscale,
                            digit_probs_for_gate=gate_probs,
                        )
                        puzzle_sb = (
                            self._puzzle_shortcut_bounds_from_batch(
                                batch,
                                grad=False,
                                coupling_scale=cscale,
                                digit_probs_for_gate=gate_probs,
                            )
                            if self._has_puzzle_network()
                            else None
                        )

                loss, metrics = self.reasoner.compute_training_loss(
                    digit_probs,
                    puzzle_labels,
                    shortcut_bounds=sb,
                    puzzle_shortcut_bounds=puzzle_sb,
                )
                optimizer.zero_grad()
                loss.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in optimizer.param_groups for p in g["params"]],
                        self.config.grad_clip,
                    )
                optimizer.step()
                epoch_losses.append(loss.item())

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            batch_var = (
                statistics.pvariance(epoch_losses) if len(epoch_losses) > 1 else 0.0
            )
            self.tracker.log(
                {
                    "loss": avg_loss,
                    "stage6_epoch_batch_loss_variance": batch_var,
                    **metrics,
                },
                stage=6,
                epoch=epoch,
            )

            eval_m = self.evaluate_all(self.test_loader, stage=6)
            self.tracker.log_eval(eval_m, stage=6)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
                    f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                    f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}, "
                    f"row_acc={eval_m['row_accuracy']:.4f}"
                )

            if self._convergence_check(6, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        for p in self.reasoner.parameters():
            p.requires_grad = False
        self.reasoner.eval()
        eval_m = self.evaluate_all(self.test_loader, stage=6)
        self.tracker.log_eval(eval_m, stage=6)
        self._log_helix_health(stage=6, eval_m=eval_m)
        calib_m = self.evaluate_shortcut_calibration(self.test_loader)
        if calib_m:
            self.tracker.log_eval(calib_m, stage=6)
            print(
                f"  Shortcut calibration (Stage 6 exit): "
                f"row_acc={calib_m['shortcut_row_accuracy']:.4f} r={calib_m['shortcut_row_pearson_r']:.3f} | "
                f"col_acc={calib_m['shortcut_col_accuracy']:.4f} r={calib_m['shortcut_col_pearson_r']:.3f} | "
                f"box_acc={calib_m['shortcut_box_accuracy']:.4f} r={calib_m['shortcut_box_pearson_r']:.3f}"
            )
        _g = lambda k: f"{eval_m[k]:.3f}" if k in eval_m else "n/a"
        print(
            "  Stage 6 complete. "
            f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
            f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}\n"
            f"  Group acc  row: R={eval_m['row_accuracy']:.3f} G={_g('grounder_row_accuracy')} | "
            f"col: R={eval_m['col_accuracy']:.3f} G={_g('grounder_col_accuracy')} | "
            f"box: R={eval_m['box_accuracy']:.3f} G={_g('grounder_box_accuracy')}"
        )

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def _make_patience(self, stage: int) -> Optional[_PatienceState]:
        """Return a fresh _PatienceState for *stage*, or None if patience=0."""
        if self.config.convergence_patience <= 0:
            return None
        return _PatienceState(
            metric=_STAGE_PRIMARY_METRIC.get(stage, "digit_accuracy"),
            patience=self.config.convergence_patience,
            delta=self.config.convergence_eval_delta,
            device=self.device,
        )

    # ------------------------------------------------------------------
    # P5-5 v4: curriculum-wide AdamW + per-stage warmup/cosine schedule.
    # ------------------------------------------------------------------
    def _build_curriculum_optimizer(
        self, params, base_lr: float, stage: int
    ) -> torch.optim.Optimizer:
        """Optimiser for curriculum stages. AdamW + ViT betas when enabled.

        Stage-5 / Stage-6 LR overrides apply here; pass the *unoverridden*
        base_lr and we'll swap it for the override if set.
        """
        if stage == 5 and self.config.stage5_lr_override is not None:
            base_lr = float(self.config.stage5_lr_override)
        if stage == 6 and self.config.stage6_lr_override is not None:
            base_lr = float(self.config.stage6_lr_override)
        if bool(self.config.curriculum_use_adamw):
            return torch.optim.AdamW(
                params,
                lr=base_lr,
                betas=(float(self.config.curriculum_beta1),
                       float(self.config.curriculum_beta2)),
                weight_decay=float(self.config.curriculum_weight_decay),
            )
        return torch.optim.Adam(params, lr=base_lr)

    def _stage_base_lr(self, default_lr: float, stage: int) -> float:
        """Resolve the stage's base LR after applying overrides."""
        if stage == 5 and self.config.stage5_lr_override is not None:
            return float(self.config.stage5_lr_override)
        if stage == 6 and self.config.stage6_lr_override is not None:
            return float(self.config.stage6_lr_override)
        return float(default_lr)

    def _apply_stage_lr(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        epoch_1based: int,
        total_epochs: int,
    ) -> float:
        """Apply per-stage warmup+cosine if enabled. Returns the new LR."""
        import math
        warmup_frac = float(self.config.curriculum_warmup_frac)
        cosine_on = bool(self.config.curriculum_cosine_schedule)
        e = max(1, epoch_1based)
        warmup_ep = max(1, int(warmup_frac * total_epochs)) if warmup_frac > 0 else 0
        if warmup_ep > 0 and e <= warmup_ep:
            lr = base_lr * (e / float(warmup_ep))
        elif cosine_on:
            decay_e = e - warmup_ep
            decay_total = max(1, total_epochs - warmup_ep)
            lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * decay_e / decay_total))
        else:
            lr = base_lr
        for g in optimizer.param_groups:
            g["lr"] = lr
        return lr

    def _convergence_check(
        self,
        stage: int,
        patience: Optional[_PatienceState],
        eval_m: Dict[str, float],
        epoch: int,
    ) -> bool:
        """Return True when the epoch loop should stop.

        When patience is active: always calls patience.step() so the best
        checkpoint is tracked from epoch 0, but will not *stop* training until
        at least ``convergence_patience_min_epochs`` have elapsed.  This gives
        stages whose primary metric initially dips (e.g. Stage 4 when shortcut
        coupling is first introduced) time to recover before patience triggers.
        Falls back to loss-plateau detection (``is_converged``) otherwise.
        """
        if patience is not None:
            exhausted = patience.step(eval_m, self.grounder, self.reasoner)
            min_ep = self.config.convergence_patience_min_epochs
            if exhausted and epoch + 1 >= max(1, min_ep):
                print(
                    f"  Converged at epoch {epoch + 1} "
                    f"(patience={self.config.convergence_patience}, "
                    f"best {patience.metric}={patience.best_val:.4f})"
                )
                return True
            return False
        if self.tracker.is_converged("loss", stage=stage):
            print(f"  Converged at epoch {epoch + 1}")
            return True
        return False

    def _restore_best(self, patience: Optional[_PatienceState]) -> None:
        """Restore the best checkpoint saved by *patience* (no-op if None)."""
        if patience is not None:
            patience.restore(self.grounder, self.reasoner)

    # ------------------------------------------------------------------
    # P5-0 Joint Training Loop (curriculum_mode = "joint")
    # ------------------------------------------------------------------

    def _joint_training_loop(self) -> None:
        """End-to-end training with no curriculum staging.

        Pipeline: assumes ``stage1_digit_bootstrap()`` has already run. Ensures all
        shortcut + puzzle networks exist, unfreezes everything, then runs a single
        loop where every batch contributes:

            L_total = L_digit_CE(cell_labels)  +  L_reasoner_BCE(puzzle_label)

        The reasoner forward uses full coupled fusion (digits + group + puzzle
        shortcuts). Shortcut and puzzle-shortcut networks receive gradient through
        the reasoner; no explicit teacher-distillation term. This isolates curriculum
        staging vs. unified end-to-end optimization under the same architecture.
        """
        print("\n=== Joint Training (P5-0): all parameters end-to-end ===")
        if not self._has_shortcut_networks():
            self.grounder.add_shortcut_networks()
        if not self._has_puzzle_network():
            self.grounder.add_puzzle_network()

        self.grounder.unfreeze_all()
        for p in self.reasoner.parameters():
            p.requires_grad = True
        self.reasoner.train()

        params = list(self.grounder.get_trainable_parameters()) + list(
            self.reasoner.parameters()
        )
        optimizer = torch.optim.Adam(params, lr=self.config.learning_rate)

        # Use stage 6 patience semantics (primary metric = reasoner_puzzle_accuracy).
        patience = self._make_patience(6)
        max_epochs = self.config.max_epochs_joint
        print(
            f"  Joint loop: max_epochs={max_epochs}, "
            f"patience={self.config.convergence_patience}, "
            f"min_epochs={self.config.convergence_patience_min_epochs}"
        )

        ramp_on = bool(self.config.joint_apply_coupling_ramp)
        ramp_frac = max(1e-6, min(1.0, float(self.config.coupling_ramp_epoch_fraction)))
        n_ramp = max(1, int(max_epochs * ramp_frac))
        sch = (self.config.coupling_schedule or "linear_ramp").strip().lower()
        if ramp_on:
            print(
                f"  Joint coupling ramp: schedule={sch}, "
                f"first {n_ramp}/{max_epochs} epochs (frac={ramp_frac})"
            )
        distill_on = bool(self.config.joint_apply_grounder_distill)
        if distill_on:
            # Make sure the grounder has shortcut+puzzle nets (compute_stage5_loss requires them).
            if not self._has_shortcut_networks():
                self.grounder.add_shortcut_networks()
            if not self._has_puzzle_network():
                self.grounder.add_puzzle_network()
            print("  Joint grounder distillation: ON (Stage-5-equivalent term).")

        for epoch in range(max_epochs):
            if ramp_on:
                progress = min(1.0, float(epoch + 1) / float(n_ramp))
                if sch == "linear_ramp":
                    coupling_scale = progress
                elif sch == "cosine":
                    coupling_scale = 0.5 * (1.0 - math.cos(math.pi * progress))
                else:
                    coupling_scale = 1.0
            else:
                coupling_scale = 1.0

            epoch_losses: List[float] = []
            for batch in self.train_loader:
                puzzle_labels = batch["puzzle_label"].to(self.device)
                cell_labels = batch["cell_labels"].to(self.device)

                digit_probs = self._get_digit_probs_from_batch(batch)
                shortcut_bounds = self._shortcut_bounds_from_batch(
                    batch, grad=True, coupling_scale=coupling_scale,
                    digit_probs_for_gate=digit_probs,
                )
                puzzle_shortcut_bounds = self._puzzle_shortcut_bounds_from_batch(
                    batch, grad=True, coupling_scale=coupling_scale,
                    digit_probs_for_gate=digit_probs,
                )

                r_loss, _ = self.reasoner.compute_training_loss(
                    digit_probs,
                    puzzle_labels,
                    shortcut_bounds=shortcut_bounds,
                    puzzle_shortcut_bounds=puzzle_shortcut_bounds,
                )

                masked = self._compute_digit_loss_masked(batch)
                if masked is not None:
                    d_loss = masked
                elif self.grounder.shared_module is not None:
                    grid_img = batch["grid_image"].to(self.device)
                    d_loss, _ = self.grounder.compute_stage1_loss_shared(
                        grid_img, cell_labels
                    )
                else:
                    cell_imgs = batch["cell_images"].to(self.device)
                    d_loss, _ = self.grounder.compute_stage1_loss(
                        cell_imgs, cell_labels
                    )

                total = d_loss + r_loss

                if distill_on:
                    # Stage-5-equivalent distillation: train grounder shortcuts +
                    # puzzle head against digits-only Reasoner targets (detached).
                    distill_bounds = self._collect_reasoner_bounds_digits_only(batch)
                    grid_img = batch["grid_image"].to(self.device)
                    if self.grounder.shared_module is not None:
                        s5_loss, _ = self.grounder.compute_stage5_loss_shared(
                            grid_img, cell_labels, distill_bounds, puzzle_labels_gt=None
                        )
                    else:
                        cell_imgs = batch["cell_images"].to(self.device)
                        row_imgs = batch["row_images"].to(self.device)
                        col_imgs = batch["col_images"].to(self.device)
                        box_imgs = batch["box_images"].to(self.device)
                        s5_loss, _ = self.grounder.compute_stage5_loss(
                            cell_imgs, cell_labels, row_imgs, col_imgs, box_imgs,
                            grid_img, distill_bounds, puzzle_labels_gt=None,
                        )
                    total = total + s5_loss

                optimizer.zero_grad()
                total.backward()
                if self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
                optimizer.step()
                epoch_losses.append(total.item())

            avg = sum(epoch_losses) / max(1, len(epoch_losses))
            self.tracker.log({"loss": avg}, stage=6, epoch=epoch)
            eval_m = self.evaluate_all(self.test_loader, stage=6)
            self.tracker.log_eval(eval_m, stage=6)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"  Joint epoch {epoch + 1}: loss={avg:.4f}, "
                    f"digit_acc={eval_m['digit_accuracy']:.4f}, "
                    f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
                    f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}"
                )

            if self._convergence_check(6, patience, eval_m, epoch):
                break

        self._restore_best(patience)
        eval_m = self.evaluate_all(self.test_loader, stage=6)
        self.tracker.log_eval(eval_m, stage=6)
        self._log_helix_health(stage=6, eval_m=eval_m)
        print(
            f"  Joint training complete. "
            f"digit_acc={eval_m['digit_accuracy']:.4f}, "
            f"reasoner_puzzle_acc={eval_m['reasoner_puzzle_accuracy']:.4f}, "
            f"grounder_puzzle_acc={eval_m['grounder_puzzle_accuracy']:.4f}"
        )

    # ------------------------------------------------------------------

    def train(self) -> Dict[str, float]:
        """Execute 6-stage HELIX (staged) or unified end-to-end training (joint, P5-0)."""
        mode = (self.config.curriculum_mode or "staged").strip().lower()
        if mode not in ("staged", "joint"):
            raise ValueError(
                f"curriculum_mode must be 'staged' or 'joint', got {self.config.curriculum_mode!r}"
            )

        print("=" * 60)
        if mode == "joint":
            print("  HELIX Training (curriculum_mode=joint; P5-0 ablation)")
        else:
            print("  HELIX Phase 1 Training (6-stage + coupling)")
            print(f"  Cycles: {self.config.num_cycles}")
        print("=" * 60)

        self._stage2_width_early_stopped = False

        self.stage1_digit_bootstrap()

        if self.config.transfer_stage1_only:
            print("\n[P5-2 transfer] transfer_stage1_only=True — skipping Stages 2–6.")
            final = self.evaluate_all(self.test_loader, stage=0)
            self.tracker.log_eval(final, stage=0)
            self.tracker.finish(final)
            for k, v in final.items():
                print(f"  {k}: {v:.4f}")
            return final

        if mode == "joint":
            self._joint_training_loop()
            if self.config.joint_followup_stage5:
                print(
                    "\n=== Joint follow-up: Stage 5 (freeze reasoner, train shortcuts) ==="
                )
                self.stage5_puzzle_shortcut()
                if self.config.joint_followup_stage6:
                    print(
                        "\n=== Joint follow-up: Stage 6 (Reasoner recovery) ==="
                    )
                    self.stage6_reasoner_final_coupled_training()
        else:
            for cycle in range(self.config.num_cycles):
                if self.config.num_cycles > 1:
                    print(f"\n{'='*60}")
                    print(f"  Cycle {cycle + 1}/{self.config.num_cycles}")
                    print(f"{'='*60}")

                self.stage2_reasoner_training()
                self.stage3_shortcut_grounding()
                self.stage4_reasoner_coupled_training()
                if not self.config.skip_stage5:
                    self.stage5_puzzle_shortcut()
                else:
                    print("\n=== Stage 5: SKIPPED (skip_stage5=True) ===")
                self.stage6_reasoner_final_coupled_training()

        final = self.evaluate_all(self.test_loader, stage=0)
        self.tracker.log_eval(final, stage=0)

        ckpt = (self.config.checkpoint_save_path or "").strip()
        if ckpt:
            from dataclasses import asdict

            ckpt_path = Path(ckpt)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "grounder_state": self.grounder.state_dict(),
                    "reasoner_state": self.reasoner.state_dict(),
                    "config": asdict(self.config),
                },
                ckpt_path,
            )
            print(f"Checkpoint saved: {ckpt_path.resolve()}")

        extra_summary: Optional[Dict[str, Any]] = None
        if self._stage2_width_early_stopped:
            extra_summary = {"protocol_note": "stage2_early_stopped_width_alarm"}
        self.tracker.finish(final, extra_summary=extra_summary)

        if self.config.puzzle_experiment_dir:
            self.run_puzzle_experiment_bundle()

        print("\n" + "=" * 60)
        print("  HELIX Training Complete")
        print("=" * 60)
        for k, v in final.items():
            print(f"  {k}: {v:.4f}")

        return final
