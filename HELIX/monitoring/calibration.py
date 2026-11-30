"""Digit calibration metrics (ECE, NLL) for HELIX evaluation (Direction 4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def multiclass_ece_torch(
    probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_bins: int = 15,
) -> torch.Tensor:
    """Expected calibration error for multiclass (confidence = max prob).

    Args:
        probs: (N, C) on CPU or CUDA
        labels: (N,) integer class indices
    """
    conf, pred = probs.max(dim=-1)
    acc = pred.eq(labels).float()
    ece = probs.new_zeros(())
    n = float(probs.shape[0])
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = mask.float().sum()
        if cnt.item() == 0:
            continue
        bin_acc = acc[mask].mean()
        bin_conf = conf[mask].mean()
        ece = ece + (cnt / n) * (bin_acc - bin_conf).abs()
    return ece


def mean_nll_torch(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Mean cross-entropy with temperature-scaled logits."""
    t = max(float(temperature), 1e-8)
    return F.cross_entropy(logits / t, labels, reduction="mean")
