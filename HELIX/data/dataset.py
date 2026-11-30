"""ViSudo-PC (4×4 MNIST) loading for HELIX.

Expects an extracted ViSudo split directory (or a tree containing ``split::01`` /
``split__01`` style paths). Files used per split: ``{split}_puzzle_pixels.txt``,
``{split}_puzzle_labels.txt``, ``{split}_cell_labels.txt`` for split in
``train`` / ``test`` / ``valid``.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from HELIX.config import DataPolicy


def resolve_visudo_data_dir(data_dir: str, visudo_relative_root: str = "") -> str:
    """Return absolute search root for ViSudo text files."""
    base = Path(data_dir).expanduser()
    rel = (visudo_relative_root or "").strip()
    if rel:
        base = base / rel
    return str(base.resolve())


def _find_split_dir(
    data_dir: Path, split: str, *, path_must_contain: str = ""
) -> Path:
    pixels_name = f"{split}_puzzle_pixels.txt"
    direct = data_dir / pixels_name
    if direct.is_file():
        return data_dir
    matches: List[Path] = []
    for p in data_dir.rglob(pixels_name):
        if p.is_file():
            matches.append(p.parent)
    if not matches:
        raise FileNotFoundError(
            f"No {pixels_name} under {data_dir}. "
            "Extract ViSudo-PC (e.g. 4×4 MNIST zip) so puzzle text files are reachable."
        )
    needle = (path_must_contain or "").strip()
    if needle:
        filtered = [m for m in matches if needle in str(m)]
        if not filtered:
            raise FileNotFoundError(
                f"No {pixels_name} under {data_dir} with path containing {needle!r} "
                f"(found {len(matches)} other matches)."
            )
        if len(filtered) > 1:
            raise FileNotFoundError(
                f"Ambiguous ViSudo root: {len(filtered)} paths contain {needle!r}. "
                "Narrow visudo_relative_root / data_dir or use a more specific filter."
            )
        return filtered[0]
    matches.sort(key=lambda x: len(str(x)))
    return matches[0]


_CELL_LABEL_RE = re.compile(r"^(?:mnist|fmnist|emnist|kmnist)_(\d+)$", re.I)


def _parse_cell_label(token: str) -> int:
    token = token.strip()
    m = _CELL_LABEL_RE.match(token)
    if m:
        return int(m.group(1))
    return int(token)


def _puzzle_label_from_fields(a: float, b: float) -> int:
    """ViSudo uses two columns (one-hot style); first column 1 => valid puzzle."""
    if a >= b:
        return 1
    return 0


def _build_group_views(
    cells: np.ndarray, puzzle_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """cells: (ps*ps, 28, 28) float in [0,1]."""
    ps = puzzle_size
    box_side = int(ps**0.5)

    row_stripes = []
    for r in range(ps):
        stripe = np.concatenate([cells[r * ps + c] for c in range(ps)], axis=1)
        row_stripes.append(stripe)
    row_images = np.stack(row_stripes, axis=0)

    col_stripes = []
    for c in range(ps):
        stripe = np.concatenate([cells[r * ps + c] for r in range(ps)], axis=0)
        col_stripes.append(stripe)
    col_images = np.stack(col_stripes, axis=0)

    box_images = []
    for br in range(box_side):
        for bc in range(box_side):
            # Assemble a box as box_side rows of box_side patches each.
            rows_of_patches: List[np.ndarray] = []
            for dr in range(box_side):
                row_patches = []
                for dc in range(box_side):
                    r = br * box_side + dr
                    c = bc * box_side + dc
                    row_patches.append(cells[r * ps + c])
                rows_of_patches.append(np.concatenate(row_patches, axis=1))
            box_images.append(np.concatenate(rows_of_patches, axis=0))
    box_images = np.stack(box_images, axis=0)

    grid_rows = []
    for r in range(ps):
        grid_rows.append(np.concatenate([cells[r * ps + c] for c in range(ps)], axis=1))
    grid_image = np.concatenate(grid_rows, axis=0)

    return row_images, col_images, box_images, grid_image


def _group_valid_from_cell_labels(
    cell_labels: np.ndarray, puzzle_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Sudoku validity for 4x4 given ground-truth digit ids.

    Returns:
      row_valid: (ps,) int64
      col_valid: (ps,) int64
      box_valid: (ps,) int64   where boxes are ordered row-major.
    """
    ps = puzzle_size
    box_side = int(ps**0.5)
    if box_side * box_side != ps:
        raise ValueError(f"puzzle_size must be a perfect square; got {puzzle_size}")

    all_digits = np.arange(ps, dtype=np.int64)

    row_valid = np.zeros(ps, dtype=np.int64)
    for r in range(ps):
        row_digits = cell_labels[r * ps : (r + 1) * ps]
        row_valid[r] = int(np.array_equal(np.sort(row_digits), all_digits))

    col_valid = np.zeros(ps, dtype=np.int64)
    for c in range(ps):
        col_digits = np.array([cell_labels[c + r * ps] for r in range(ps)], dtype=np.int64)
        col_valid[c] = int(np.array_equal(np.sort(col_digits), all_digits))

    box_valid = np.zeros(ps, dtype=np.int64)
    for br in range(box_side):
        for bc in range(box_side):
            box_idx = br * box_side + bc
            box_digits = []
            for dr in range(box_side):
                for dc in range(box_side):
                    r = br * box_side + dr
                    c = bc * box_side + dc
                    box_digits.append(cell_labels[r * ps + c])
            box_digits_arr = np.asarray(box_digits, dtype=np.int64)
            box_valid[box_idx] = int(np.array_equal(np.sort(box_digits_arr), all_digits))

    return row_valid, col_valid, box_valid


class ViSudoDataset(Dataset):
    # Optional per-puzzle cell mask (bool, shape (ps*ps,)) attached after construction
    # by top-down Stage 0 setup. When set, __getitem__ emits ``cell_mask`` for that
    # puzzle. Other consumers ignore the field if they don't look it up.
    _stage0_cell_mask: Optional[np.ndarray] = None  # shape (n_puzzles, ps*ps), bool

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        puzzle_size: int = 4,
        *,
        path_must_contain: str = "",
    ):
        if split not in ("train", "test", "valid"):
            raise ValueError(f"split must be train|test|valid, got {split}")
        self.split = split
        self.puzzle_size = puzzle_size
        self.ps2 = puzzle_size * puzzle_size
        self._root = _find_split_dir(
            Path(data_dir), split, path_must_contain=path_must_contain
        )

        pix_path = self._root / f"{split}_puzzle_pixels.txt"
        lab_path = self._root / f"{split}_puzzle_labels.txt"
        cell_path = self._root / f"{split}_cell_labels.txt"

        self._pixels: List[np.ndarray] = []
        self._puzzle_labels: List[int] = []
        self._cell_labels: List[np.ndarray] = []

        with pix_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                vals = np.array(line.split("\t"), dtype=np.float32)
                expected = self.ps2 * 28 * 28
                if vals.size != expected:
                    raise ValueError(
                        f"Expected {expected} pixel values per line, got {vals.size}"
                    )
                cells = vals.reshape(self.ps2, 28, 28)
                self._pixels.append(cells)

        with lab_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    self._puzzle_labels.append(int(float(parts[0])))
                else:
                    self._puzzle_labels.append(
                        _puzzle_label_from_fields(float(parts[0]), float(parts[1]))
                    )

        with cell_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                toks = line.split("\t")
                if len(toks) != self.ps2:
                    raise ValueError(
                        f"Expected {self.ps2} cell labels per line, got {len(toks)}"
                    )
                self._cell_labels.append(
                    np.array([_parse_cell_label(t) for t in toks], dtype=np.int64)
                )

        if not (len(self._pixels) == len(self._puzzle_labels) == len(self._cell_labels)):
            raise ValueError(
                f"Length mismatch: pixels={len(self._pixels)}, "
                f"puzzle_labels={len(self._puzzle_labels)}, "
                f"cell_labels={len(self._cell_labels)}"
            )

        # Remap raw digit labels to 0..(ps-1). The ViSudo-PC "transfer" strategy
        # uses an arbitrary 4-element MNIST subset per split (e.g. {1,6,7,8})
        # which would index out-of-range against a ps-class digit head. For the
        # "simple" strategy this remap is the identity.
        all_labels = np.concatenate(self._cell_labels)
        uniq = np.sort(np.unique(all_labels))
        if uniq.size > self.puzzle_size:
            raise ValueError(
                f"Found {uniq.size} unique cell-label values ({uniq.tolist()}); "
                f"expected at most puzzle_size={self.puzzle_size}"
            )
        if not np.array_equal(uniq, np.arange(uniq.size, dtype=np.int64)):
            remap = {int(v): i for i, v in enumerate(uniq)}
            self._cell_labels = [
                np.array([remap[int(x)] for x in arr], dtype=np.int64)
                for arr in self._cell_labels
            ]

    def __len__(self) -> int:
        return len(self._pixels)

    def __getitem__(self, idx: int) -> dict:
        cells = self._pixels[idx]
        row_images, col_images, box_images, grid_image = _build_group_views(
            cells, self.puzzle_size
        )
        cell_labels = self._cell_labels[idx]
        row_valid, col_valid, box_valid = _group_valid_from_cell_labels(
            cell_labels, self.puzzle_size
        )
        out = {
            "cell_images": torch.from_numpy(cells.copy()),
            "cell_labels": torch.from_numpy(cell_labels.copy()),
            "row_valid": torch.from_numpy(row_valid.copy()),
            "col_valid": torch.from_numpy(col_valid.copy()),
            "box_valid": torch.from_numpy(box_valid.copy()),
            "puzzle_label": torch.tensor(self._puzzle_labels[idx], dtype=torch.long),
            "row_images": torch.from_numpy(row_images.copy()),
            "col_images": torch.from_numpy(col_images.copy()),
            "box_images": torch.from_numpy(box_images.copy()),
            "grid_image": torch.from_numpy(grid_image.copy()),
        }
        if self._stage0_cell_mask is not None:
            out["cell_mask"] = torch.from_numpy(self._stage0_cell_mask[idx].copy())
        return out


def get_bootstrap_subset(
    dataset: Dataset,
    data_policy: DataPolicy,
    seed: Optional[int] = None,
) -> Subset:
    n = len(dataset)
    k = max(1, int(n * data_policy.bootstrap_fraction))
    rng = random.Random(seed if seed is not None else 42)
    indices = sorted(rng.sample(range(n), min(k, n)))
    return Subset(dataset, indices)


def get_topdown_stage0_subset(
    dataset: "ViSudoDataset",
    data_policy: DataPolicy,
    num_digits: int,
    seed: Optional[int] = None,
) -> Tuple[Subset, np.ndarray]:
    """Top-down Stage 0 subset selection (see stage0_topdown_design.md).

    Returns the sampled puzzles wrapped in a ``Subset`` plus a per-puzzle cell mask
    keyed by **the underlying dataset index** (not the Subset position). The mask
    is a bool array of shape (ps*ps,) marking which cells in that puzzle should
    contribute to the digit CE loss. Unsampled cells are zeroed out by the trainer
    before averaging.

    Sampling procedure:
      1. Enumerate every (puzzle_idx, cell_idx, label) triple over the dataset.
      2. Group by label and sample ``ceil(N_class * fraction)`` per class uniformly.
      3. Group sampled cells back into puzzles → the Subset contains every puzzle
         with at least one sampled cell; the mask records which cells are active.
    """
    if not hasattr(dataset, "_cell_labels"):
        raise TypeError(
            "get_topdown_stage0_subset requires a ViSudoDataset (got "
            f"{type(dataset).__name__}); accessing _cell_labels directly."
        )
    fraction = float(data_policy.stage0_per_class_fraction)
    if not (0.0 < fraction <= 1.0):
        raise ValueError(
            f"stage0_per_class_fraction must be in (0, 1], got {fraction}"
        )
    rng = random.Random(seed if seed is not None else 42)

    # Step 1: bucket (puzzle_idx, cell_idx) by digit class.
    per_class: List[List[Tuple[int, int]]] = [[] for _ in range(num_digits)]
    for p_idx, labels in enumerate(dataset._cell_labels):  # type: ignore[attr-defined]
        for c_idx, lab in enumerate(labels.tolist()):
            if 0 <= int(lab) < num_digits:
                per_class[int(lab)].append((p_idx, c_idx))

    # Step 2: sample per class.
    sampled: List[Tuple[int, int]] = []
    for cls, pool in enumerate(per_class):
        if not pool:
            continue
        k = max(1, int(np.ceil(len(pool) * fraction)))
        k = min(k, len(pool))
        sampled.extend(rng.sample(pool, k))

    # Step 3: build a (n_puzzles, ps*ps) bool mask and attach to the dataset.
    n_puzzles = len(dataset)
    cells_per_puzzle = dataset.ps2  # type: ignore[attr-defined]
    full_mask = np.zeros((n_puzzles, cells_per_puzzle), dtype=bool)
    for p_idx, c_idx in sampled:
        full_mask[p_idx, c_idx] = True

    dataset._stage0_cell_mask = full_mask  # type: ignore[attr-defined]
    puzzle_indices = sorted({p for p, _ in sampled})
    return Subset(dataset, puzzle_indices), full_mask
