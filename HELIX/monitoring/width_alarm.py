"""Stage 2 interval-width alarm state machine (eval-to-eval, not every epoch).

``reasoner_puzzle_width_mean`` can be slightly negative from float noise; comparisons
use ``effective_width = max(0, width)`` for threshold checks. Spike detection uses
raw consecutive values so sign/rounding flips remain visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


def effective_puzzle_width(width_mean: float) -> float:
    return max(0.0, float(width_mean))


@dataclass
class WidthAlarmState:
    prev_raw_width: Optional[float] = None
    consecutive_breach_evals: int = 0


def step_width_alarm(
    state: WidthAlarmState,
    reasoner_puzzle_width_mean: float,
    *,
    width_alarm_threshold: Optional[float],
    width_spike_abs_delta: Optional[float],
    patience_evals: int,
) -> Tuple[WidthAlarmState, Optional[Dict[str, Any]]]:
    """One Stage 2 eval step. Returns (new_state, alarm_details_or_none).

    A *breach* is: (effective_width > threshold) OR (spike > delta when prev exists).
    Alarm *fires* when breach is True for ``patience_evals`` consecutive evals.
    """
    w_raw = float(reasoner_puzzle_width_mean)
    w_eff = effective_puzzle_width(w_raw)
    breach = False
    reasons: list[str] = []
    details: Dict[str, Any] = {
        "reasoner_puzzle_width_mean": w_raw,
        "effective_width": w_eff,
    }

    if width_alarm_threshold is not None and w_eff > float(width_alarm_threshold):
        breach = True
        reasons.append("high_width")

    if width_spike_abs_delta is not None and state.prev_raw_width is not None:
        spike = abs(w_raw - float(state.prev_raw_width))
        details["width_spike_abs"] = spike
        if spike > float(width_spike_abs_delta):
            breach = True
            reasons.append("spike")
    elif width_spike_abs_delta is not None:
        details["width_spike_abs"] = None

    if breach:
        consecutive = state.consecutive_breach_evals + 1
    else:
        consecutive = 0

    new_state = WidthAlarmState(
        prev_raw_width=w_raw,
        consecutive_breach_evals=consecutive,
    )

    pat = max(1, int(patience_evals))
    if not breach or consecutive < pat:
        return new_state, None

    details["reasons"] = reasons
    details["consecutive_breach_evals"] = consecutive
    return new_state, details


def merge_width_alarm_config_from_json(
    data: Dict[str, Any],
) -> Tuple[Optional[float], Optional[float]]:
    """Read optional keys from a JSON object. Unknown keys ignored."""
    t_out: Optional[float] = None
    s_out: Optional[float] = None
    if "width_alarm_threshold" in data:
        t_out = float(data["width_alarm_threshold"])
    if "width_spike_abs_delta" in data:
        s_out = float(data["width_spike_abs_delta"])
    return t_out, s_out
