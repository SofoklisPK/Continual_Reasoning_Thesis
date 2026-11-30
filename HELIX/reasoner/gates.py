""" Differentiable fuzzy gates with bidirectional interval inference.

Includes weighted Łukasiewicz connectives, **product t-norm** aggregation
(``NaryProductInterval``), and the dual **probabilistic OR** / product t-conorm
(``NaryProbabilisticOrInterval``, 1 - prod(1 - x_i)) via De Morgan + product AND.
"""

from typing import List, Tuple

import torch
import torch.nn as nn


def _pair_indices(n: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def iv_negate(bounds: torch.Tensor) -> torch.Tensor:
    """Interval (Łukasiewicz) negation: [lower, upper] ↦ [1-upper, 1-lower]."""

    return torch.stack([1.0 - bounds[..., 1], 1.0 - bounds[..., 0]], dim=-1)


class LukAnd(nn.Module):
    """Weighted Lukasiewicz AND (t-norm) with interval bound propagation.

    Upward:  out = clamp(bias + sum(w_i * x_i) - W + 1, 0, 1)
    Downward: tightens child bounds given parent and sibling bounds.
    """

    def __init__(self, n_inputs: int):
        super().__init__()
        self.n_inputs = n_inputs
        self.weights = nn.Parameter(torch.ones(n_inputs))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_upward(self, bounds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bounds: (..., n_inputs, 2) last dim is [lower, upper]
        Returns:
            (..., 2) output bounds
        """
        w = self.weights.clamp(min=1e-4)
        w_sum = w.sum()
        lo = (self.bias + (w * bounds[..., 0]).sum(-1) - w_sum + 1).clamp(0.0, 1.0)
        hi = (self.bias + (w * bounds[..., 1]).sum(-1) - w_sum + 1).clamp(0.0, 1.0)
        return torch.stack([lo, hi], dim=-1)

    def forward_downward(
        self, parent_bounds: torch.Tensor, child_bounds: torch.Tensor
    ) -> torch.Tensor:
        """Tighten child bounds given parent constraints.

        Only tightens lower bound when parent lower > 0 (otherwise the
        clamped AND output trivially satisfies >= 0). Only tightens upper
        bound when parent upper < 1. After tightening, ensures lower <= upper
        to avoid contradictory intervals.

        Args:
            parent_bounds: (..., 2) output bounds to propagate downward
            child_bounds:  (..., n_inputs, 2) current child bounds
        Returns:
            (..., n_inputs, 2) tightened child bounds
        """
        w = self.weights.clamp(min=1e-4)
        w_sum = w.sum()

        weighted_lo = w * child_bounds[..., 0]
        weighted_hi = w * child_bounds[..., 1]
        total_w_lo = weighted_lo.sum(-1, keepdim=True)
        total_w_hi = weighted_hi.sum(-1, keepdim=True)

        sibling_hi = total_w_hi - weighted_hi
        sibling_lo = total_w_lo - weighted_lo

        p_lo = parent_bounds[..., 0:1]
        p_hi = parent_bounds[..., 1:2]

        raw_lo = (p_lo - self.bias - sibling_hi + w_sum - 1) / w
        raw_hi = (p_hi - self.bias - sibling_lo + w_sum - 1) / w

        lo_in_range = (raw_lo >= 0.0) & (raw_lo <= 1.0)
        hi_in_range = (raw_hi >= 0.0) & (raw_hi <= 1.0)

        new_lo = torch.where(lo_in_range & (p_lo > 1e-7), raw_lo, child_bounds[..., 0])
        new_hi = torch.where(hi_in_range & (p_hi < 1.0 - 1e-7), raw_hi, child_bounds[..., 1])

        tight_lo = torch.max(child_bounds[..., 0], new_lo)
        tight_hi = torch.min(child_bounds[..., 1], new_hi)
        tight_lo = torch.min(tight_lo, tight_hi)

        return torch.stack([tight_lo, tight_hi], dim=-1)

    def forward(self, bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(bounds)


class NaryProductInterval(nn.Module):
    """N-ary product t-norm on interval truth bounds with bidirectional tightening.

    Upward: lower output = ∏ lower_i, upper output = ∏ upper_i (clamped to [0,1]).

    Downward: conservative multiplicative tightening (assumes independent operand
    intervals; see ``HELIX/docs/research/interval_valued_fuzzy_logic_note.md`` for
    richer interval-valued t-norm theory).

    No learnable parameters (unlike ``LukAnd``).
    """

    def __init__(self, n_inputs: int):
        super().__init__()
        self.n_inputs = n_inputs

    def forward_upward(self, bounds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bounds: (..., n_inputs, 2) last dim is [lower, upper]
        Returns:
            (..., 2) output bounds
        """
        lo = bounds[..., 0].prod(dim=-1).clamp(0.0, 1.0)
        hi = bounds[..., 1].prod(dim=-1).clamp(0.0, 1.0)
        lo_final = torch.minimum(lo, hi)
        hi_final = torch.maximum(lo, hi)
        return torch.stack([lo_final, hi_final], dim=-1)

    def forward_downward(
        self, parent_bounds: torch.Tensor, child_bounds: torch.Tensor
    ) -> torch.Tensor:
        """Tighten child bounds from product parent using interval end-point rules.

        For sibling products S_hi = ∏_{j≠i} upper_j and S_lo = ∏_{j≠i} lower_j:
          lower_i ≥ parent_lo / S_hi,   upper_i ≤ parent_hi / S_lo
        (guards mirror ``LukAnd`` for inactive parent facets).
        """
        eps = 1e-7
        lo = child_bounds[..., 0]
        hi = child_bounds[..., 1]

        lo_c = lo.clamp_min(eps)
        hi_c = hi.clamp_min(eps)
        sum_log_lo = torch.log(lo_c).sum(dim=-1, keepdim=True)
        sum_log_hi = torch.log(hi_c).sum(dim=-1, keepdim=True)
        sib_lo = torch.exp(sum_log_lo - torch.log(lo_c))
        sib_hi = torch.exp(sum_log_hi - torch.log(hi_c))

        p_lo = parent_bounds[..., 0:1]
        p_hi = parent_bounds[..., 1:2]

        raw_lo = (p_lo / sib_hi.clamp_min(eps)).clamp(0.0, 1.0)
        raw_hi = (p_hi / sib_lo.clamp_min(eps)).clamp(0.0, 1.0)

        lo_in_range = (raw_lo >= 0.0) & (raw_lo <= 1.0)
        hi_in_range = (raw_hi >= 0.0) & (raw_hi <= 1.0)

        new_lo = torch.where(lo_in_range & (p_lo > eps), raw_lo, lo)
        new_hi = torch.where(hi_in_range & (p_hi < 1.0 - eps), raw_hi, hi)

        tight_lo = torch.maximum(lo, new_lo)
        tight_hi = torch.minimum(hi, new_hi)
        tight_lo = torch.minimum(tight_lo, tight_hi)

        return torch.stack([tight_lo, tight_hi], dim=-1)

    def forward(self, bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(bounds)


class NaryProbabilisticOrInterval(nn.Module):
    """N-ary product t-conorm (probabilistic OR): 1 - ∏(1 - x_i).

    This is the **De Morgan dual** of the product t-norm under the same interval
    negation used elsewhere: OR(x) = NOT( AND( NOT(x) ) ) with **product** AND
    on (1-x), hence y_lo = 1 - ∏(1 - x_hi), y_hi = 1 - ∏(1 - x_lo) in the
    parallel-endpoint HELIX convention.

    Pairs naturally with ``NaryProductInterval`` for puzzle-level AND in fuzzy
    logic and neural-symbolic literature (product t-norm + probabilistic sum).
    No learnable parameters.
    """

    def __init__(self, n_inputs: int):
        super().__init__()
        self.n_inputs = n_inputs
        self._prod = NaryProductInterval(n_inputs)

    def forward_upward(self, bounds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bounds: (..., n_inputs, 2) last dim is [lower, upper]
        Returns:
            (..., 2) output bounds
        """
        z = iv_negate(bounds)
        q = self._prod.forward_upward(z)
        return iv_negate(q)

    def forward_downward(
        self, parent_bounds: torch.Tensor, child_bounds: torch.Tensor
    ) -> torch.Tensor:
        z_child = iv_negate(child_bounds)
        q_parent = iv_negate(parent_bounds)
        z_tight = self._prod.forward_downward(q_parent, z_child)
        return iv_negate(z_tight)

    def forward(self, bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(bounds)


class LukOr(nn.Module):
    """Weighted Lukasiewicz OR (t-conorm) via De Morgan: OR(x) = NOT(AND(NOT(x)))."""

    def __init__(self, n_inputs: int):
        super().__init__()
        self.and_gate = LukAnd(n_inputs)

    def _negate(self, bounds: torch.Tensor) -> torch.Tensor:
        return iv_negate(bounds)

    def forward_upward(self, bounds: torch.Tensor) -> torch.Tensor:
        and_out = self.and_gate.forward_upward(self._negate(bounds))
        return self._negate(and_out)

    def forward_downward(
        self, parent_bounds: torch.Tensor, child_bounds: torch.Tensor
    ) -> torch.Tensor:
        parent_and = self._negate(parent_bounds)
        child_and = self._negate(child_bounds)
        tight_and = self.and_gate.forward_downward(parent_and, child_and)
        return self._negate(tight_and)

    def forward(self, bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(bounds)


class AllDifferentGate(nn.Module):
    """ExactlyOne constraint for a group of cells on one digit.

    ExactlyOne = AND(AtLeastOne, NOT(AND(c_i, c_j)) for all i < j)
    """

    def __init__(self, group_size: int, cell_or: str = "luk"):
        super().__init__()
        self.group_size = group_size
        self.pairs = _pair_indices(group_size)
        co = (cell_or or "luk").strip().lower()
        if co == "probabilistic":
            self.or_gate = NaryProbabilisticOrInterval(group_size)
        elif co == "luk":
            self.or_gate = LukOr(group_size)
        else:
            raise ValueError(f"cell_or must be 'probabilistic' or 'luk', got {cell_or!r}")
        self.pair_and_gates = nn.ModuleList([LukAnd(2) for _ in self.pairs])
        self.combine = LukAnd(1 + len(self.pairs))

    def _compute_components(
        self, cell_bounds: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """Compute internal component bounds (used in both upward and downward)."""
        at_least_one = self.or_gate.forward_upward(cell_bounds)
        pair_excls = []
        for (i, j), gate in zip(self.pairs, self.pair_and_gates):
            pair_in = torch.stack(
                [cell_bounds[..., i, :], cell_bounds[..., j, :]], dim=-2
            )
            pair_and = gate.forward_upward(pair_in)
            neg = torch.stack(
                [1.0 - pair_and[..., 1], 1.0 - pair_and[..., 0]], dim=-1
            )
            pair_excls.append(neg)
        components = torch.stack([at_least_one] + pair_excls, dim=-2)
        return at_least_one, pair_excls, components

    def forward_upward(self, cell_bounds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cell_bounds: (..., group_size, 2) bounds for one digit across cells
        Returns:
            (..., 2) ExactlyOne truth bounds
        """
        _, _, components = self._compute_components(cell_bounds)
        return self.combine.forward_upward(components)

    def forward_downward(
        self, parent_bounds: torch.Tensor, cell_bounds: torch.Tensor
    ) -> torch.Tensor:
        """Propagate ExactlyOne bounds down to cell digit bounds.

        Args:
            parent_bounds: (..., 2) ExactlyOne bounds from above
            cell_bounds:   (..., group_size, 2) current cell digit bounds
        Returns:
            (..., group_size, 2) tightened cell digit bounds
        """
        at_least_one, pair_excls, components = self._compute_components(cell_bounds)
        tightened_comp = self.combine.forward_downward(parent_bounds, components)

        tightened_alo = tightened_comp[..., 0, :]

        result_lo = cell_bounds[..., 0].clone()
        result_hi = cell_bounds[..., 1].clone()

        from_or = self.or_gate.forward_downward(tightened_alo, cell_bounds)
        result_lo = torch.max(result_lo, from_or[..., 0])
        result_hi = torch.min(result_hi, from_or[..., 1])

        for k, ((i, j), gate) in enumerate(zip(self.pairs, self.pair_and_gates)):
            pe = tightened_comp[..., k + 1, :]
            and_bounds = torch.stack(
                [1.0 - pe[..., 1], 1.0 - pe[..., 0]], dim=-1
            )
            pair_cb = torch.stack(
                [
                    torch.stack([result_lo[..., i], result_hi[..., i]], dim=-1),
                    torch.stack([result_lo[..., j], result_hi[..., j]], dim=-1),
                ],
                dim=-2,
            )
            tight_pair = gate.forward_downward(and_bounds, pair_cb)
            result_lo[..., i] = torch.max(result_lo[..., i], tight_pair[..., 0, 0])
            result_hi[..., i] = torch.min(result_hi[..., i], tight_pair[..., 0, 1])
            result_lo[..., j] = torch.max(result_lo[..., j], tight_pair[..., 1, 0])
            result_hi[..., j] = torch.min(result_hi[..., j], tight_pair[..., 1, 1])

        return torch.stack([result_lo, result_hi], dim=-1)

    def forward(self, cell_bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(cell_bounds)


class ExistsDigitGate(nn.Module):
    """Existence of a digit within a group (OR over cells).

    For a Sudoku group of size == number of digits, requiring every digit
    to exist is equivalent to the original ExactlyOne constraint
    (because there are exactly ps cells and ps digits).
    """

    def __init__(self, group_size: int, cell_or: str = "luk"):
        super().__init__()
        self.group_size = group_size
        co = (cell_or or "luk").strip().lower()
        if co == "probabilistic":
            self.or_gate = NaryProbabilisticOrInterval(group_size)
        elif co == "luk":
            self.or_gate = LukOr(group_size)
        else:
            raise ValueError(f"cell_or must be 'probabilistic' or 'luk', got {cell_or!r}")

    def forward_upward(self, cell_bounds: torch.Tensor) -> torch.Tensor:
        """OR over cells for one digit.

        Args:
            cell_bounds: (..., group_size, 2) bounds for one digit across cells
        Returns:
            (..., 2) existence truth bounds
        """
        return self.or_gate.forward_upward(cell_bounds)

    def forward_downward(
        self, parent_bounds: torch.Tensor, cell_bounds: torch.Tensor
    ) -> torch.Tensor:
        """Propagate existence constraint back to cell digit bounds."""
        return self.or_gate.forward_downward(parent_bounds, cell_bounds)

    def forward(self, cell_bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(cell_bounds)


class GroupValidityGate(nn.Module):
    """Validity for a row/column/box.

    In HELIX we implement this via:
      ValidGroup = AND_d ExistsDigit(d)

    For Sudoku groups where group_size == num_digits (e.g., 4x4 and 9x9), the
    existence constraint is equivalent to exactly-one.
    """

    def __init__(self, group_size: int, num_digits: int, cell_or: str = "luk"):
        super().__init__()
        self.num_digits = num_digits
        self.digit_gates = nn.ModuleList(
            [ExistsDigitGate(group_size, cell_or=cell_or) for _ in range(num_digits)]
        )
        self.combine = LukAnd(num_digits)

    def forward_upward(self, cell_bounds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cell_bounds: (..., group_size, num_digits, 2) per-cell digit bounds
        Returns:
            (..., 2) group validity bounds
        """
        digit_results = []
        for d, gate in enumerate(self.digit_gates):
            digit_results.append(gate.forward_upward(cell_bounds[..., d, :]))
        stacked = torch.stack(digit_results, dim=-2)
        return self.combine.forward_upward(stacked)

    def forward_downward(
        self, parent_bounds: torch.Tensor, cell_bounds: torch.Tensor
    ) -> torch.Tensor:
        """Propagate group validity down to cell digit bounds.

        Args:
            parent_bounds: (..., 2) group validity bounds
            cell_bounds:   (..., group_size, num_digits, 2) current cell digit bounds
        Returns:
            (..., group_size, num_digits, 2) tightened cell digit bounds
        """
        digit_results = []
        for d, gate in enumerate(self.digit_gates):
            digit_results.append(gate.forward_upward(cell_bounds[..., d, :]))
        ad_stacked = torch.stack(digit_results, dim=-2)

        tightened_ad = self.combine.forward_downward(parent_bounds, ad_stacked)

        # Avoid in-place slice writes into a tensor that is used for gradient
        # computation. Build per-digit outputs and stack functionally instead.
        digit_out = []
        for d, gate in enumerate(self.digit_gates):
            tightened_cells = gate.forward_downward(
                tightened_ad[..., d, :], cell_bounds[..., d, :]
            )
            lo = torch.max(cell_bounds[..., d, 0], tightened_cells[..., 0])
            hi = torch.min(cell_bounds[..., d, 1], tightened_cells[..., 1])
            digit_out.append(torch.stack([lo, hi], dim=-1))

        return torch.stack(digit_out, dim=-2)

    def forward(self, cell_bounds: torch.Tensor) -> torch.Tensor:
        return self.forward_upward(cell_bounds)
