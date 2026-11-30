"""HELIX Reasoner: full logical graph with bidirectional inference.

Graph: digit inputs -> AllDifferent -> structural row/col/box validity
       -> (per group) LukAnd fusion with Grounder shortcut (sigmoid as [p,p])
       -> puzzle validity (aggregate over fused groups: product t-norm or normalized Łuk mean).

When shortcut_bounds is None, neutral [1,1] shortcut evidence is used so fusion
reduces to structural-only (Stage 1–2 / teacher for Stage 3). When shortcut
bounds are provided, the Reasoner logically conjoins structure + perception.

Training uses ONLY the puzzle classification label at the output node.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from HELIX.config import HELIXConfig
from HELIX.reasoner.gates import GroupValidityGate, LukAnd, NaryProductInterval


class Reasoner(nn.Module):
    """Hierarchical Sudoku validity Reasoner with shortcut coupling."""

    def __init__(self, config: HELIXConfig):
        super().__init__()
        self.config = config
        ps = config.puzzle_size
        nd = config.num_digits
        self.ps = ps
        self.nd = nd
        self.box_side = int(ps ** 0.5)
        self.bidir_max_iterations = config.bidir_max_iterations
        self.bidir_eps = config.bidir_convergence_eps

        cell_or = (config.cell_or or "luk").strip().lower()
        if cell_or not in ("probabilistic", "luk"):
            raise ValueError(f"cell_or must be 'probabilistic' or 'luk', got {config.cell_or!r}")
        self.row_gates = nn.ModuleList(
            [GroupValidityGate(ps, nd, cell_or=cell_or) for _ in range(ps)]
        )
        self.col_gates = nn.ModuleList(
            [GroupValidityGate(ps, nd, cell_or=cell_or) for _ in range(ps)]
        )
        self.box_gates = nn.ModuleList(
            [GroupValidityGate(ps, nd, cell_or=cell_or) for _ in range(ps)]
        )
        n_constraints = ps * 3
        agg = (config.puzzle_aggregate or "product").strip().lower()
        if agg == "product":
            self.puzzle_gate = NaryProductInterval(n_constraints)
        elif agg == "mean":
            self.puzzle_gate = LukAnd(n_constraints)
            # Normalized Łuk: upward = arithmetic mean of operands (compensative).
            self._make_conjunction_gate_fixed_normalized(self.puzzle_gate)
        else:
            raise ValueError(
                f"puzzle_aggregate must be 'mean' or 'product', got {config.puzzle_aggregate!r}"
            )
        self.puzzle_fusion_gate = LukAnd(2)
        self._make_conjunction_gate_fixed(self.puzzle_fusion_gate)

        self._group_names: List[str] = []
        for r in range(ps):
            self._group_names.append(f"row_{r}")
        for c in range(ps):
            self._group_names.append(f"col_{c}")
        for b in range(ps):
            self._group_names.append(f"box_{b}")

        # Fuse structural group validity with shortcut NN truth interval (p, p)
        self.fusion_gates = nn.ModuleDict(
            {name: LukAnd(2) for name in self._group_names}
        )

    @staticmethod
    def _make_conjunction_gate_fixed(gate: LukAnd) -> None:
        """Set a conjunction gate to deterministic Łukasiewicz AND semantics.

        This encodes the logical rule directly:
          - all weights = 1
          - bias = 0
        and freezes those parameters (no training drift).
        """
        with torch.no_grad():
            gate.weights.fill_(1.0)
            gate.bias.zero_()
        gate.weights.requires_grad_(False)
        gate.bias.requires_grad_(False)

    @staticmethod
    def _make_conjunction_gate_fixed_normalized(gate: LukAnd) -> None:
        """Set a conjunction gate to deterministic Łukasiewicz semantics, normalized by arity.

        If we set all weights to `1/n_inputs`, then w_sum=1 and the upward
        Łukasiewicz AND reduces to out = clamp(bias + sum(x_i)/n_inputs, 0, 1).
        """
        with torch.no_grad():
            gate.weights.fill_(1.0 / float(gate.n_inputs))
            gate.bias.zero_()
        gate.weights.requires_grad_(False)
        gate.bias.requires_grad_(False)

    def _cell_bounds_from_probs(self, digit_probs: torch.Tensor) -> torch.Tensor:
        return torch.stack([digit_probs, digit_probs], dim=-1)

    @staticmethod
    def _collapse_bounds(bounds: torch.Tensor) -> torch.Tensor:
        """L=U ablation: collapse [lo, hi] to [m, m] where m = (lo+hi)/2.

        The last dim is the interval dim (length 2). Idempotent on already-degenerate
        intervals. Used only when ``config.reasoner_force_collapse_bounds`` is True.
        """
        mid = (bounds[..., 0] + bounds[..., 1]) * 0.5
        return torch.stack([mid, mid], dim=-1)

    def _neutral_shortcut_bounds(self, batch_size: int, ref: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Vacuous shortcut evidence [1,1] so LukAnd(structural, neutral) == structural."""
        device, dtype = ref.device, ref.dtype
        one = torch.ones(batch_size, 2, device=device, dtype=dtype)
        return {name: one for name in self._group_names}

    def _neutral_puzzle_shortcut_bounds(self, batch_size: int, ref: torch.Tensor) -> torch.Tensor:
        """Vacuous puzzle shortcut evidence [1,1] so fusion keeps structural puzzle."""
        device, dtype = ref.device, ref.dtype
        return torch.ones(batch_size, 2, device=device, dtype=dtype)

    def _get_row_cells(self, all_bounds: torch.Tensor, row: int) -> torch.Tensor:
        start = row * self.ps
        return all_bounds[:, start : start + self.ps, :, :]

    def _get_col_cells(self, all_bounds: torch.Tensor, col: int) -> torch.Tensor:
        indices = [col + r * self.ps for r in range(self.ps)]
        return all_bounds[:, indices, :, :]

    def _get_box_cells(self, all_bounds: torch.Tensor, box_idx: int) -> torch.Tensor:
        bs = self.box_side
        br = (box_idx // bs) * bs
        bc = (box_idx % bs) * bs
        indices = []
        for di in range(bs):
            for dj in range(bs):
                indices.append((br + di) * self.ps + (bc + dj))
        return all_bounds[:, indices, :, :]

    def _get_group_cells(self, all_bounds: torch.Tensor, name: str) -> torch.Tensor:
        prefix, idx_str = name.split("_")
        idx = int(idx_str)
        if prefix == "row":
            return self._get_row_cells(all_bounds, idx)
        elif prefix == "col":
            return self._get_col_cells(all_bounds, idx)
        else:
            return self._get_box_cells(all_bounds, idx)

    def _get_gate(self, name: str) -> GroupValidityGate:
        prefix, idx_str = name.split("_")
        idx = int(idx_str)
        if prefix == "row":
            return self.row_gates[idx]
        elif prefix == "col":
            return self.col_gates[idx]
        else:
            return self.box_gates[idx]

    def _merge_group_tightened_into_input(
        self,
        input_bounds: torch.Tensor,
        name: str,
        tightened: torch.Tensor,
    ) -> torch.Tensor:
        """Merge tightened group cell bounds into global cell tensor.

        tightened: (B, group_size, num_digits, 2)
        input_bounds: (B, ps*ps, num_digits, 2)
        """
        prefix, idx_str = name.split("_")
        idx = int(idx_str)

        lo_base = input_bounds[..., 0]  # (B, ps*ps, nd)
        hi_base = input_bounds[..., 1]  # (B, ps*ps, nd)
        lo_t = tightened[..., 0]  # (B, ps, nd)
        hi_t = tightened[..., 1]  # (B, ps, nd)

        bsz, _, nd = lo_base.shape
        device = input_bounds.device
        dtype = lo_t.dtype

        # Build an index vector mapping the tightened group cells -> global cell indices.
        if prefix == "row":
            cell_idx = torch.arange(
                idx * self.ps, idx * self.ps + self.ps, device=device, dtype=torch.long
            )
        elif prefix == "col":
            cell_idx = torch.tensor(
                [idx + j * self.ps for j in range(self.ps)],
                device=device,
                dtype=torch.long,
            )
        else:
            bs = self.box_side
            br = (idx // bs) * bs
            bc = (idx % bs) * bs
            idxs: List[int] = []
            for di in range(bs):
                for dj in range(bs):
                    r = br + di
                    c = bc + dj
                    idxs.append(r * self.ps + c)
            cell_idx = torch.tensor(idxs, device=device, dtype=torch.long)

        # Sentinels so max/min preserve base bounds for cells outside this group.
        lo_update = torch.full(
            (bsz, self.ps * self.ps, nd), -1.0, device=device, dtype=dtype
        )
        hi_update = torch.full(
            (bsz, self.ps * self.ps, nd), 2.0, device=device, dtype=dtype
        )
        index = cell_idx.view(1, self.ps, 1).expand(bsz, self.ps, nd)
        lo_update = lo_update.scatter(dim=1, index=index, src=lo_t)
        hi_update = hi_update.scatter(dim=1, index=index, src=hi_t)

        merged_lo = torch.maximum(lo_base, lo_update)
        merged_hi = torch.minimum(hi_base, hi_update)

        lo_final = torch.minimum(merged_lo, merged_hi)
        hi_final = torch.maximum(merged_lo, merged_hi)

        return torch.stack([lo_final, hi_final], dim=-1)

    def _upward_pass(
        self,
        input_bounds: torch.Tensor,
        shortcut_bounds: Dict[str, torch.Tensor],
        puzzle_shortcut_bounds: torch.Tensor,
        stored_fused: Dict[str, torch.Tensor],
        stored_puzzle: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        """Structural from digits, then fuse with shortcut bounds -> puzzle."""
        structural: Dict[str, torch.Tensor] = {}
        fused: Dict[str, torch.Tensor] = {}

        for name in self._group_names:
            cells = self._get_group_cells(input_bounds, name)
            gate = self._get_gate(name)
            structural[name] = gate.forward_upward(cells)
            pair = torch.stack(
                [structural[name], shortcut_bounds[name]], dim=-2
            )
            raw_fused = self.fusion_gates[name].forward_upward(pair)
            if name in stored_fused:
                lo = torch.max(raw_fused[..., 0], stored_fused[name][..., 0])
                hi = torch.min(raw_fused[..., 1], stored_fused[name][..., 1])
                fused[name] = torch.stack([lo, hi], dim=-1)
            else:
                fused[name] = raw_fused

        all_gv = torch.stack([fused[n] for n in self._group_names], dim=-2)
        structural_puzzle = self.puzzle_gate.forward_upward(all_gv)
        puzzle_pair = torch.stack([structural_puzzle, puzzle_shortcut_bounds], dim=-2)
        raw_puzzle = self.puzzle_fusion_gate.forward_upward(puzzle_pair)
        if stored_puzzle is not None:
            lo = torch.max(raw_puzzle[..., 0], stored_puzzle[..., 0])
            hi = torch.min(raw_puzzle[..., 1], stored_puzzle[..., 1])
            puzzle_bounds = torch.stack([lo, hi], dim=-1)
        else:
            puzzle_bounds = raw_puzzle

        return structural, fused, puzzle_bounds

    def _downward_pass(
        self,
        input_bounds: torch.Tensor,
        structural: Dict[str, torch.Tensor],
        shortcut_bounds: Dict[str, torch.Tensor],
        puzzle_shortcut_bounds: torch.Tensor,
        fused: Dict[str, torch.Tensor],
        puzzle_bounds: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Puzzle -> fused -> fusion split -> structural -> GroupValidity into cells."""
        all_gv = torch.stack([fused[n] for n in self._group_names], dim=-2)
        structural_puzzle = self.puzzle_gate.forward_upward(all_gv)
        puzzle_pair = torch.stack([structural_puzzle, puzzle_shortcut_bounds], dim=-2)
        tightened_pair = self.puzzle_fusion_gate.forward_downward(puzzle_bounds, puzzle_pair)
        tightened_structural_puzzle = tightened_pair[..., 0, :]
        tightened_gv = self.puzzle_gate.forward_downward(
            tightened_structural_puzzle, all_gv
        )

        new_fused: Dict[str, torch.Tensor] = {}
        for i, name in enumerate(self._group_names):
            lo = torch.max(fused[name][..., 0], tightened_gv[..., i, 0])
            hi = torch.min(fused[name][..., 1], tightened_gv[..., i, 1])
            # Empty intersection (lo > hi): collapse to [0, 0] for a well-formed interval.
            ok = lo <= hi + 1e-6
            lo_f = torch.where(ok, lo, torch.zeros_like(lo))
            hi_f = torch.where(ok, hi, torch.zeros_like(hi))
            new_fused[name] = torch.stack([lo_f, hi_f], dim=-1)

        updated_input_bounds = input_bounds
        for name in self._group_names:
            pair = torch.stack(
                [structural[name], shortcut_bounds[name]], dim=-2
            )
            tight_pair = self.fusion_gates[name].forward_downward(
                new_fused[name], pair
            )
            tight_structural = tight_pair[..., 0, :]
            cells = self._get_group_cells(updated_input_bounds, name)
            gate = self._get_gate(name)
            tightened_cells = gate.forward_downward(tight_structural, cells)
            if self.config.reasoner_apply_cell_downward:
                updated_input_bounds = self._merge_group_tightened_into_input(
                    updated_input_bounds, name, tightened_cells
                )

        return updated_input_bounds, new_fused

    def forward(
        self,
        digit_probs: torch.Tensor,
        shortcut_bounds: Optional[Dict[str, torch.Tensor]] = None,
        puzzle_shortcut_bounds: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Bidirectional inference. shortcut_bounds=None uses neutral [1,1] (structural-only)."""
        batch_size = digit_probs.shape[0]
        if shortcut_bounds is None:
            shortcut_bounds = self._neutral_shortcut_bounds(batch_size, digit_probs)
        else:
            for name in self._group_names:
                if name not in shortcut_bounds:
                    raise KeyError(f"shortcut_bounds missing key {name}")
        if puzzle_shortcut_bounds is None:
            puzzle_shortcut_bounds = self._neutral_puzzle_shortcut_bounds(
                batch_size, digit_probs
            )

        input_bounds = self._cell_bounds_from_probs(digit_probs)
        stored_fused: Dict[str, torch.Tensor] = {}
        stored_puzzle: Optional[torch.Tensor] = None

        for iteration in range(self.bidir_max_iterations):
            prev_fused = {k: v.clone() for k, v in stored_fused.items()}
            prev_puzzle = (
                stored_puzzle.clone() if stored_puzzle is not None else None
            )

            structural, fused, puzzle_bounds = self._upward_pass(
                input_bounds,
                shortcut_bounds,
                puzzle_shortcut_bounds,
                stored_fused,
                stored_puzzle,
            )
            input_bounds, new_fused = self._downward_pass(
                input_bounds,
                structural,
                shortcut_bounds,
                puzzle_shortcut_bounds,
                fused,
                puzzle_bounds,
            )

            if self.config.reasoner_force_collapse_bounds:
                input_bounds = self._collapse_bounds(input_bounds)
                new_fused = {k: self._collapse_bounds(v) for k, v in new_fused.items()}
                puzzle_bounds = self._collapse_bounds(puzzle_bounds)

            stored_fused = new_fused
            stored_puzzle = puzzle_bounds

            if iteration > 0 and prev_puzzle is not None:
                max_change = (puzzle_bounds - prev_puzzle).abs().max().item()
                for name in self._group_names:
                    c = (
                        new_fused[name] - prev_fused[name]
                    ).abs().max().item()
                    max_change = max(max_change, c)
                if max_change < self.bidir_eps:
                    break

        result = dict(stored_fused)
        result["puzzle"] = stored_puzzle
        return result

    def compute_training_loss(
        self,
        digit_probs: torch.Tensor,
        puzzle_labels: torch.Tensor,
        shortcut_bounds: Optional[Dict[str, torch.Tensor]] = None,
        puzzle_shortcut_bounds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        all_bounds = self.forward(
            digit_probs,
            shortcut_bounds=shortcut_bounds,
            puzzle_shortcut_bounds=puzzle_shortcut_bounds,
        )
        puzzle_bounds = all_bounds["puzzle"]
        labels = puzzle_labels.float()
        loss = labels * (1.0 - puzzle_bounds[:, 0]) + (1.0 - labels) * puzzle_bounds[
            :, 1
        ]
        total_loss = loss.mean()

        metrics = {
            "reasoner_loss": total_loss.item(),
            "puzzle_lower": puzzle_bounds[:, 0].mean().item(),
            "puzzle_upper": puzzle_bounds[:, 1].mean().item(),
        }
        for name in self._group_names:
            b = all_bounds[name]
            metrics[f"{name}_lower"] = b[:, 0].mean().item()
            metrics[f"{name}_upper"] = b[:, 1].mean().item()

        return total_loss, metrics

    def get_all_bounds(
        self,
        digit_probs: torch.Tensor,
        shortcut_bounds: Optional[Dict[str, torch.Tensor]] = None,
        puzzle_shortcut_bounds: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.forward(
                digit_probs,
                shortcut_bounds=shortcut_bounds,
                puzzle_shortcut_bounds=puzzle_shortcut_bounds,
            )
