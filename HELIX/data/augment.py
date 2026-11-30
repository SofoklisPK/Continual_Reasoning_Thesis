"""Validity-preserving augmentations for ViSudo-PC puzzles.

Each operation preserves Sudoku validity (so puzzle_label is invariant):
  1. Permute row bands     (groups of box_side rows)
  2. Permute col bands     (groups of box_side cols)
  3. Permute rows within each band
  4. Permute cols within each band
  5. Transpose (rows <-> cols)
  6. Optional digit relabeling — permute digit identities consistently.
     Only safe when the model has no fixed semantic mapping per digit, e.g.
     the ViT-only baseline. Disable for HELIX curriculum runs where the
     digit head learns symbol identity from labels.

Applied as a wrapper around ViSudoDataset: emits the same dict but with
augmented cells / labels / group views.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from HELIX.data.dataset import (
    ViSudoDataset,
    _build_group_views,
    _group_valid_from_cell_labels,
)


def _apply_validity_preserving(
    cells: np.ndarray,           # (ps*ps, 28, 28)
    cell_labels: np.ndarray,     # (ps*ps,)
    puzzle_size: int,
    *,
    rng: np.random.Generator,
    relabel_digits: bool,
):
    ps = puzzle_size
    bs = int(round(ps ** 0.5))
    if bs * bs != ps:
        return cells, cell_labels  # only square ps supported by Sudoku group structure

    # Reshape to (band_row, row_in_band, band_col, col_in_band, 28, 28).
    cell_img = cells.reshape(bs, bs, bs, bs, 28, 28)
    cell_lab = cell_labels.reshape(bs, bs, bs, bs)

    # 1. Permute row bands.
    rb = rng.permutation(bs)
    cell_img = cell_img[rb]
    cell_lab = cell_lab[rb]
    # 2. Permute col bands.
    cb = rng.permutation(bs)
    cell_img = cell_img[:, :, cb]
    cell_lab = cell_lab[:, :, cb]
    # 3. Permute rows within each band.
    for i in range(bs):
        p = rng.permutation(bs)
        cell_img[i] = cell_img[i, p]
        cell_lab[i] = cell_lab[i, p]
    # 4. Permute cols within each band.
    for j in range(bs):
        p = rng.permutation(bs)
        cell_img[:, :, j] = cell_img[:, :, j, p]
        cell_lab[:, :, j] = cell_lab[:, :, j, p]
    # 5. Optional transpose (rows <-> cols).
    if rng.random() < 0.5:
        cell_img = cell_img.transpose(2, 3, 0, 1, 4, 5)
        cell_lab = cell_lab.transpose(2, 3, 0, 1)
    # 6. Optional digit relabel (consistent permutation of digit identities).
    if relabel_digits:
        unique = np.unique(cell_lab)
        perm = rng.permutation(unique)
        mapping = {int(u): int(p) for u, p in zip(unique, perm)}
        cell_lab = np.vectorize(mapping.get)(cell_lab)

    cells_out = cell_img.reshape(ps * ps, 28, 28).astype(cells.dtype, copy=False)
    labels_out = cell_lab.reshape(ps * ps).astype(cell_labels.dtype, copy=False)
    return cells_out, labels_out


class AugmentedViSudoDataset(Dataset):
    """Wraps ViSudoDataset; applies validity-preserving permutations at __getitem__ time.

    The wrapped split is typically "train". Validation/test should use the raw dataset.
    """

    def __init__(
        self,
        base: ViSudoDataset,
        *,
        seed: Optional[int] = None,
        relabel_digits: bool = False,
        prob: float = 1.0,
    ):
        self.base = base
        self.puzzle_size = base.puzzle_size
        self.relabel_digits = relabel_digits
        self.prob = float(prob)
        self._seed_base = seed if seed is not None else 0

    def __len__(self) -> int:
        return len(self.base)

    @property
    def _stage0_cell_mask(self):
        return self.base._stage0_cell_mask

    @_stage0_cell_mask.setter
    def _stage0_cell_mask(self, val):
        self.base._stage0_cell_mask = val

    def __getitem__(self, idx: int) -> dict:
        item = self.base[idx]
        if self.prob <= 0.0:
            return item
        if np.random.random() >= self.prob:
            return item

        # Per-call RNG so DataLoader workers don't collide on identical permutations.
        rng = np.random.default_rng(self._seed_base + idx + np.random.randint(0, 2**31))

        cells = item["cell_images"].numpy()         # (ps*ps, 28, 28)
        cell_labels = item["cell_labels"].numpy()   # (ps*ps,)
        cells_aug, labels_aug = _apply_validity_preserving(
            cells, cell_labels, self.puzzle_size,
            rng=rng, relabel_digits=self.relabel_digits,
        )

        row_images, col_images, box_images, grid_image = _build_group_views(
            cells_aug, self.puzzle_size
        )
        row_valid, col_valid, box_valid = _group_valid_from_cell_labels(
            labels_aug, self.puzzle_size
        )
        out = {
            "cell_images": torch.from_numpy(cells_aug.copy()),
            "cell_labels": torch.from_numpy(labels_aug.copy()),
            "row_valid": torch.from_numpy(row_valid.copy()),
            "col_valid": torch.from_numpy(col_valid.copy()),
            "box_valid": torch.from_numpy(box_valid.copy()),
            "puzzle_label": item["puzzle_label"],
            "row_images": torch.from_numpy(row_images.copy()),
            "col_images": torch.from_numpy(col_images.copy()),
            "box_images": torch.from_numpy(box_images.copy()),
            "grid_image": torch.from_numpy(grid_image.copy()),
        }
        if "cell_mask" in item:
            out["cell_mask"] = item["cell_mask"]
        return out
