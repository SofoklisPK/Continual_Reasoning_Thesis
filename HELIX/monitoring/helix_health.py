"""HELIX Health Metrics — SCS, TAR, ICRE, HHS.

See HELIX/docs/research/helix_health_metrics.md for the formal definitions.

This module is pure: it takes raw accuracies in, returns floats out. The trainer
is responsible for running the two extra forward passes (oracle-digits and
digits-only-teacher Reasoner) and feeding the results in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# Stage weight matrix from §1.1 of the design note.
# Rows: stages 1..6. Columns: (digit, group_mean, grounder_puzzle, reasoner_puzzle).
SCS_WEIGHTS: Dict[int, Tuple[float, float, float, float]] = {
    1: (1.0, 0.0, 0.0, 0.0),
    2: (0.2, 0.0, 0.0, 0.8),
    3: (0.2, 0.5, 0.0, 0.3),
    4: (0.1, 0.2, 0.0, 0.7),
    5: (0.1, 0.2, 0.4, 0.3),
    6: (0.1, 0.2, 0.2, 0.5),
}

# Joint training uses Stage 6 weights as the "desired end state" proxy.
JOINT_SCS_WEIGHTS = SCS_WEIGHTS[6]

# Below this raw accuracy, the teacher signal is considered too close to chance
# for TAR to be meaningful. We return nan instead.
TEACHER_AT_CHANCE_THRESHOLD = 0.55

# Cap TAR in [0, 1.2] so a single trainee-exceeds-teacher spike does not mask
# other weak components in the HHS min.
TAR_CAP = 1.2

# Small epsilon for ICRE denominator (above-chance space).
_EPS = 1e-6


def _above_chance(acc: Optional[float]) -> Optional[float]:
    """Rescale binary accuracy to [0, 1] above-chance space (chance = 0.5)."""
    if acc is None or math.isnan(acc):
        return None
    return max(0.0, (acc - 0.5) / 0.5)


def compute_scs(
    stage: int,
    digit_acc: Optional[float],
    group_mean_acc: Optional[float],
    grounder_puzzle_acc: Optional[float],
    reasoner_puzzle_acc: Optional[float],
) -> float:
    """Stage Competency Score — weighted aggregate of above-chance accuracies."""
    weights = SCS_WEIGHTS.get(stage, JOINT_SCS_WEIGHTS)
    values = (
        _above_chance(digit_acc),
        _above_chance(group_mean_acc),
        _above_chance(grounder_puzzle_acc),
        _above_chance(reasoner_puzzle_acc),
    )
    total = 0.0
    weight_sum = 0.0
    for w, v in zip(weights, values):
        if w <= 0.0:
            continue
        if v is None:
            # Component missing at this stage — drop its weight from the sum to
            # avoid penalising stages where the network doesn't exist yet.
            continue
        total += w * v
        weight_sum += w
    if weight_sum == 0.0:
        return 0.0
    return total / weight_sum


def compute_tar(
    trainee_acc: Optional[float], teacher_acc: Optional[float]
) -> Tuple[float, Optional[str]]:
    """Teacher-Alignment Ratio = trainee_acc / teacher_acc (raw accuracies).

    Returns (tar, flag). When the teacher is too close to chance to be
    informative, returns (nan, 'teacher_at_chance').
    """
    if trainee_acc is None or teacher_acc is None:
        return float("nan"), "missing_input"
    if math.isnan(trainee_acc) or math.isnan(teacher_acc):
        return float("nan"), "nan_input"
    if teacher_acc < TEACHER_AT_CHANCE_THRESHOLD:
        return float("nan"), "teacher_at_chance"
    return min(TAR_CAP, trainee_acc / teacher_acc), None


def compute_icre(
    reasoner_puzzle_acc: Optional[float],
    reasoner_oracle_puzzle_acc: Optional[float],
) -> float:
    """Input-Conditioned Reasoner Efficiency in above-chance space."""
    r = _above_chance(reasoner_puzzle_acc)
    r_oracle = _above_chance(reasoner_oracle_puzzle_acc)
    if r is None or r_oracle is None:
        return float("nan")
    return r / max(r_oracle, _EPS)


@dataclass
class HelixHealthRecord:
    """Per-stage health metrics returned by ``compute_helix_health``."""
    stage: int
    scs: float
    tar_stage3: float  # nan if not applicable
    tar_stage5: float  # nan if not applicable
    icre: float        # nan if not applicable (e.g. Stage 1)
    hhs: float
    hhs_running: float
    reasoner_oracle_puzzle_acc: Optional[float]
    stage5_teacher_puzzle_acc: Optional[float]
    flags: Dict[str, str]  # diagnostic flags, keyed by metric name

    def to_log_dict(self) -> Dict[str, float]:
        d: Dict[str, float] = {
            "health_scs": self.scs,
            "health_hhs": self.hhs,
            "health_hhs_running": self.hhs_running,
        }
        if not math.isnan(self.icre):
            d["health_icre"] = self.icre
        if not math.isnan(self.tar_stage3):
            d["health_tar_stage3"] = self.tar_stage3
        if not math.isnan(self.tar_stage5):
            d["health_tar_stage5"] = self.tar_stage5
        if self.reasoner_oracle_puzzle_acc is not None:
            d["health_reasoner_oracle_puzzle_acc"] = self.reasoner_oracle_puzzle_acc
        if self.stage5_teacher_puzzle_acc is not None:
            d["health_stage5_teacher_puzzle_acc"] = self.stage5_teacher_puzzle_acc
        return d


def compute_helix_health(
    stage: int,
    eval_m: Dict[str, float],
    reasoner_oracle_puzzle_acc: Optional[float],
    stage5_teacher_puzzle_acc: Optional[float],
    prev_hhs_running: Optional[float] = None,
) -> HelixHealthRecord:
    """Compute all health metrics for a given stage.

    Args:
        stage: 1–6, or 0 for joint training (uses Stage 6 weights).
        eval_m: the dict returned by ``trainer.evaluate_all(...)``.
        reasoner_oracle_puzzle_acc: reasoner puzzle accuracy with
            one_hot(cell_labels) as digit_probs, no shortcuts.
        stage5_teacher_puzzle_acc: reasoner puzzle accuracy with current
            digit head, shortcut_bounds=None, puzzle_shortcut_bounds=None
            (i.e., the digits_only Reasoner teacher signal).
        prev_hhs_running: cumulative min HHS across all prior stages; None
            means this is the first stage.
    """
    flags: Dict[str, str] = {}

    digit_acc = eval_m.get("digit_accuracy")
    grounder_puzzle = eval_m.get("grounder_puzzle_accuracy")
    reasoner_puzzle = eval_m.get("reasoner_puzzle_accuracy")

    # Group mean. Prefer grounder group accuracies once they exist; otherwise
    # fall back to the reasoner's row/col/box accuracies (Stage 2 has no
    # grounder group head).
    g_row = eval_m.get("grounder_row_accuracy")
    g_col = eval_m.get("grounder_col_accuracy")
    g_box = eval_m.get("grounder_box_accuracy")
    if g_row is not None and g_col is not None and g_box is not None:
        group_mean = (g_row + g_col + g_box) / 3.0
    else:
        r_row = eval_m.get("row_accuracy")
        r_col = eval_m.get("col_accuracy")
        r_box = eval_m.get("box_accuracy")
        if r_row is not None and r_col is not None and r_box is not None:
            group_mean = (r_row + r_col + r_box) / 3.0
        else:
            group_mean = None

    scs = compute_scs(stage, digit_acc, group_mean, grounder_puzzle, reasoner_puzzle)

    # TAR Stage 3: grounder group vs reasoner structural group bounds.
    tar_3 = float("nan")
    if stage >= 3 and g_row is not None and g_col is not None and g_box is not None:
        trainee = (g_row + g_col + g_box) / 3.0
        r_row = eval_m.get("row_accuracy")
        r_col = eval_m.get("col_accuracy")
        r_box = eval_m.get("box_accuracy")
        if r_row is not None and r_col is not None and r_box is not None:
            teacher = (r_row + r_col + r_box) / 3.0
            tar_3, flag = compute_tar(trainee, teacher)
            if flag is not None:
                flags["tar_stage3"] = flag

    # TAR Stage 5: grounder puzzle vs digits-only-teacher reasoner puzzle.
    tar_5 = float("nan")
    if stage >= 5 and grounder_puzzle is not None and stage5_teacher_puzzle_acc is not None:
        tar_5, flag = compute_tar(grounder_puzzle, stage5_teacher_puzzle_acc)
        if flag is not None:
            flags["tar_stage5"] = flag

    # ICRE: reasoner puzzle vs oracle-digits reasoner puzzle.
    icre = float("nan")
    if reasoner_puzzle is not None and reasoner_oracle_puzzle_acc is not None:
        icre = compute_icre(reasoner_puzzle, reasoner_oracle_puzzle_acc)

    # HHS: min over the well-defined components for this stage.
    components = [scs]
    for v in (tar_3, tar_5, icre):
        if v is not None and not math.isnan(v):
            components.append(v)
    hhs = min(components) if components else float("nan")

    hhs_running = (
        hhs if prev_hhs_running is None or math.isnan(prev_hhs_running)
        else min(hhs, prev_hhs_running)
    )

    return HelixHealthRecord(
        stage=stage,
        scs=scs,
        tar_stage3=tar_3,
        tar_stage5=tar_5,
        icre=icre,
        hhs=hhs,
        hhs_running=hhs_running,
        reasoner_oracle_puzzle_acc=reasoner_oracle_puzzle_acc,
        stage5_teacher_puzzle_acc=stage5_teacher_puzzle_acc,
        flags=flags,
    )
