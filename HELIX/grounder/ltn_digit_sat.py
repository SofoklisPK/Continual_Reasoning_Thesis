"""Digit-class rehearsal and pMean aggregation via LTNtorch (Phase A).

LTN training aggregates axiom truth values into a satisfaction objective; here we use
``ltn.fuzzy_ops.AggregPMean`` for the same generalized power-mean as ``Grounder.pmean``,
keeping per-class satisfiability semantics identical to the legacy ``_pmean_error`` path.

References:
  https://logictensornetworks.github.io/LTNtorch/learningltn.html
  https://logictensornetworks.github.io/LTNtorch/fuzzy_ops.html
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

import ltn.fuzzy_ops as fuzzy_ops


def _pmean_error(values: torch.Tensor, p: float) -> torch.Tensor:
    """Same formula as ``Grounder._pmean_error`` (LTN-style per-group satisfaction)."""
    errors = (1.0 - values).clamp(min=0.0)
    return 1.0 - torch.pow(torch.mean(torch.pow(errors, p)), 1.0 / p)


def compute_digit_satisfiabilities(
    digit_nn: nn.Module,
    cell_images: torch.Tensor,
    cell_labels: torch.Tensor,
    num_digits: int,
    p: float,
    device: torch.device,
) -> List[torch.Tensor]:
    """Per-digit-class satisfiability via pMeanError (legacy semantics)."""
    flat_images = cell_images.view(-1, 28, 28).to(device)
    flat_labels = cell_labels.view(-1).to(device)
    all_probs = digit_nn(flat_images)

    sats: List[torch.Tensor] = []
    for d in range(num_digits):
        mask = flat_labels == d
        if mask.sum() == 0:
            sats.append(
                torch.tensor(1.0, device=device, dtype=all_probs.dtype)
            )
            continue
        target_probs = all_probs[mask, d]
        sats.append(_pmean_error(target_probs, p))
    return sats


def ltn_pmean_aggregate(losses: List[torch.Tensor], p: float) -> torch.Tensor:
    """Generalized power mean of scalar loss tensors using LTNtorch ``AggregPMean``."""
    if not losses:
        return torch.tensor(0.0, device="cpu")
    stacked = torch.stack([x.view(()) for x in losses])
    agg = fuzzy_ops.AggregPMean(p=p, stable=True)
    return agg(stacked)


def digit_rehearsal_loss_ltntorch(
    cell_images: torch.Tensor,
    cell_labels: torch.Tensor,
    digit_nn: nn.Module,
    pmean_p: float,
    device: torch.device,
    num_digits: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage-1 style loss: pMean over per-class (1 - satisfaction) via LTNtorch."""
    sats = compute_digit_satisfiabilities(
        digit_nn, cell_images, cell_labels, num_digits, pmean_p, device
    )
    losses = [1.0 - s for s in sats]
    total = ltn_pmean_aggregate(losses, pmean_p)
    metrics = {f"digit_sat_{i}": sats[i].item() for i in range(len(sats))}
    metrics["stage1_loss"] = total.item()
    return total, metrics
