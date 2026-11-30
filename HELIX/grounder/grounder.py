"""HELIX Grounder: manages neural predicates and computes pMean loss.

The Grounder manages perceptual grounding networks, tracks their lifecycle
across stages, and computes the unified pMean loss. Shortcut networks are
trained via MSE against scalar targets derived from the Reasoner's dual loss.

When ``HELIXConfig.grounder_use_ltntorch`` is True, digit rehearsal and combined
stage losses use LTNtorch ``AggregPMean`` (see ``HELIX.grounder.ltn_digit_sat``).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from HELIX.config import HELIXConfig
from HELIX.grounder.ltn_digit_sat import digit_rehearsal_loss_ltntorch, ltn_pmean_aggregate
from HELIX.grounder.networks import (
    DigitNN,
    DigitWithSymbolProjection,
    ValidBoxNN,
    ValidColNN,
    ValidBoxRRN,
    ValidColRRN,
    ValidRowRRN,
    ValidPuzzleVSPCNN,
    ValidPuzzleRRN,
    ValidPuzzleNN,
    ValidRowNN,
    # Experiment 1: lenet-width hierarchy
    ValidRowLeNetCNN,
    ValidColLeNetCNN,
    ValidBoxLeNetCNN,
    ValidPuzzleLeNetCNN,
    # Experiment 2: shared full-grid backbone
    FullGridBackboneA,
    FullGridBackboneB,
    FullGridSharedModule,
)
from HELIX.grounder.networks_vit import (
    FullGridViTBackbone,
    FullGridViTSharedModule,
)


@dataclass
class NetworkEntry:
    name: str
    network: nn.Module
    stage_introduced: int
    network_type: str


class Grounder:
    """Grounder with dynamic network registry and pMean loss."""

    def __init__(self, config: HELIXConfig, device: torch.device):
        self.config = config
        self.device = device
        self.registry: Dict[str, NetworkEntry] = {}
        # Either FullGridSharedModule (CNN backbones) or FullGridViTSharedModule (ViT).
        self.shared_module: Optional[nn.Module] = None
        self._init_digit_network()

    def _init_digit_network(self) -> None:
        bb = (self.config.grounder_shared_backbone or "").strip().lower()
        if bb:
            out_ch = int(self.config.shared_backbone_channels)
            if bb == "full_grid_a":
                backbone = FullGridBackboneA(
                    out_channels=out_ch, puzzle_size=self.config.puzzle_size
                )
            elif bb == "full_grid_b":
                backbone = FullGridBackboneB(out_channels=out_ch)
            elif bb == "vit":
                vit_backbone = FullGridViTBackbone(
                    embed_dim=int(self.config.vit_embed_dim),
                    num_blocks=int(self.config.vit_num_blocks),
                    num_heads=int(self.config.vit_num_heads),
                    mlp_ratio=float(self.config.vit_mlp_ratio),
                    puzzle_size=self.config.puzzle_size,
                    attn_dropout=float(self.config.vit_attn_dropout),
                    mlp_dropout=float(self.config.vit_mlp_dropout),
                    drop_path=float(self.config.vit_drop_path),
                )
                self.shared_module = FullGridViTSharedModule(
                    vit_backbone,
                    self.config.num_digits,
                    self.config.puzzle_size,
                    digit_head_position=str(self.config.vit_digit_head_position),
                ).to(self.device)
                self.add_network("digit", self.shared_module, stage=1, network_type="digit")
                return
            else:
                raise ValueError(
                    f"Unknown grounder_shared_backbone={bb!r}; expected full_grid_a | full_grid_b | vit"
                )
            self.shared_module = FullGridSharedModule(
                backbone, self.config.num_digits, self.config.puzzle_size
            ).to(self.device)
            self.add_network("digit", self.shared_module, stage=1, network_type="digit")
            return

        mode = (self.config.digit_head_mode or "symbol_4").lower()
        arch = str(self.config.digit_network_arch).lower()
        if mode in ("symbol_4", "symbol4", "4"):
            digit_nn = DigitNN(
                num_digits=self.config.num_digits,
                hidden_sizes=self.config.digit_hidden_sizes,
                arch=arch,
            ).to(self.device)
        elif mode in ("mnist10_4", "mnist10"):
            digit_nn = DigitWithSymbolProjection(
                num_symbols=self.config.num_digits,
                hidden_sizes=self.config.digit_hidden_sizes,
                arch=arch,
                num_mnist_classes=10,
                proj_learnable=self.config.digit_mnist_symbol_proj_learnable,
            ).to(self.device)
        else:
            raise ValueError(
                f"Unknown digit_head_mode={self.config.digit_head_mode!r}; "
                "expected symbol_4 | mnist10_4"
            )
        self.add_network("digit", digit_nn, stage=1, network_type="digit")

    def add_network(
        self, name: str, network: nn.Module, stage: int, network_type: str
    ) -> None:
        network = network.to(self.device)
        entry = NetworkEntry(
            name=name, network=network, stage_introduced=stage, network_type=network_type,
        )
        self.registry[name] = entry

    def add_shortcut_networks(self) -> None:
        if self.shared_module is not None:
            self.shared_module.add_group_heads(self.device)
            return
        ps = self.config.puzzle_size
        hs = self.config.shortcut_hidden_sizes
        arch = (self.config.shortcut_head_arch or "mlp").lower()
        if arch == "mlp":
            self.add_network(
                "valid_row",
                ValidRowNN(ps, hs),
                stage=3,
                network_type="row",
            )
            self.add_network(
                "valid_col",
                ValidColNN(ps, hs),
                stage=3,
                network_type="col",
            )
            self.add_network(
                "valid_box",
                ValidBoxNN(ps, hs),
                stage=3,
                network_type="box",
            )
        elif arch in ("rrn_full", "rrn_self"):
            adjacency = "full" if arch == "rrn_full" else "self"
            self.add_network(
                "valid_row",
                ValidRowRRN(
                    puzzle_size=ps,
                    hidden_size=int(self.config.puzzle_rrn_hidden_size),
                    steps=int(self.config.puzzle_rrn_steps),
                    adjacency=adjacency,
                ),
                stage=3,
                network_type="row",
            )
            self.add_network(
                "valid_col",
                ValidColRRN(
                    puzzle_size=ps,
                    hidden_size=int(self.config.puzzle_rrn_hidden_size),
                    steps=int(self.config.puzzle_rrn_steps),
                    adjacency=adjacency,
                ),
                stage=3,
                network_type="col",
            )
            self.add_network(
                "valid_box",
                ValidBoxRRN(
                    puzzle_size=ps,
                    hidden_size=int(self.config.puzzle_rrn_hidden_size),
                    steps=int(self.config.puzzle_rrn_steps),
                    adjacency=adjacency,
                ),
                stage=3,
                network_type="box",
            )
        elif arch == "lenet_cnn":
            ps = self.config.puzzle_size
            self.add_network("valid_row", ValidRowLeNetCNN(ps), stage=3, network_type="row")
            self.add_network("valid_col", ValidColLeNetCNN(ps), stage=3, network_type="col")
            self.add_network("valid_box", ValidBoxLeNetCNN(ps), stage=3, network_type="box")
        else:
            raise ValueError(
                f"Unknown shortcut_head_arch={self.config.shortcut_head_arch!r}; "
                "expected mlp | rrn_full | rrn_self | lenet_cnn"
            )

    def add_puzzle_network(self) -> None:
        if self.shared_module is not None:
            self.shared_module.add_puzzle_head(self.device)
            return
        ps = self.config.puzzle_size
        arch = str(self.config.puzzle_head_arch).lower()
        if arch == "cnn":
            hs = self.config.shortcut_hidden_sizes
            net = ValidPuzzleNN(ps, hs)
        elif arch == "rrn":
            net = ValidPuzzleRRN(
                puzzle_size=ps,
                hidden_size=int(self.config.puzzle_rrn_hidden_size),
                steps=int(self.config.puzzle_rrn_steps),
            )
        elif arch == "vspc_cnn":
            net = ValidPuzzleVSPCNN(puzzle_size=ps)
        elif arch == "lenet_cnn":
            net = ValidPuzzleLeNetCNN(puzzle_size=ps)
        else:
            raise ValueError(
                f"Unsupported puzzle_head_arch={self.config.puzzle_head_arch!r}; "
                "expected 'cnn', 'rrn', 'vspc_cnn', or 'lenet_cnn'."
            )
        self.add_network(
            "valid_puzzle", net, stage=5, network_type="puzzle"
        )

    def has_shortcut_networks(self) -> bool:
        if "valid_row" in self.registry:
            return True
        return self.shared_module is not None and self.shared_module.group_heads is not None

    def has_puzzle_network(self) -> bool:
        if "valid_puzzle" in self.registry:
            return True
        return self.shared_module is not None and self.shared_module.puzzle_head is not None

    def freeze_all(self) -> None:
        for entry in self.registry.values():
            for param in entry.network.parameters():
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        for entry in self.registry.values():
            for param in entry.network.parameters():
                param.requires_grad = True

    def get_all_parameters(self) -> List[nn.Parameter]:
        params = []
        for entry in self.registry.values():
            params.extend(entry.network.parameters())
        return params

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        params = []
        for entry in self.registry.values():
            for p in entry.network.parameters():
                if p.requires_grad:
                    params.append(p)
        return params

    # ----------------------------------------------------------------
    # Satisfiability computation (LTN-style pMeanError)
    # ----------------------------------------------------------------

    def compute_all_group_probs_shared(self, grid_image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run shared backbone once; return per-group sigmoid probs {name: (B,)}.

        Used by _shortcut_bounds_from_batch to avoid redundant backbone passes.
        """
        assert self.shared_module is not None
        all_bounds = self.shared_module.forward_all_groups(grid_image)
        return {k: v.squeeze(-1) for k, v in all_bounds.items()}

    def compute_puzzle_prob_shared(self, grid_image: torch.Tensor) -> torch.Tensor:
        """Puzzle validity probability via shared backbone: (B,)."""
        assert self.shared_module is not None
        return self.shared_module.forward_puzzle(grid_image).squeeze(-1)

    def compute_stage1_loss_shared(
        self, grid_image: torch.Tensor, cell_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 1 loss for shared-backbone mode.

        Args:
            grid_image:  (B, 112, 112) full puzzle grid
            cell_labels: (B, ps, ps) integer digit labels
        """
        assert self.shared_module is not None
        logits_all = self.shared_module.forward_digit_logits(grid_image)  # (B, ps*ps, nd)
        B, N, nd = logits_all.shape
        logits_flat = logits_all.reshape(B * N, nd)
        labels_flat = cell_labels.reshape(B * N).long()
        loss = F.cross_entropy(logits_flat, labels_flat)
        acc = (logits_flat.argmax(dim=-1) == labels_flat).float().mean().item()
        return loss, {"stage1_loss": loss.item(), "digit_acc": acc}

    @staticmethod
    def _pmean_error(values: torch.Tensor, p: float = 2.0) -> torch.Tensor:
        """pMeanError: 1 - (mean((1 - v)^p))^(1/p). Returns scalar in [0, 1]."""
        errors = (1.0 - values).clamp(min=0.0)
        return 1.0 - torch.pow(torch.mean(torch.pow(errors, p)), 1.0 / p)

    def compute_digit_satisfiabilities(
        self, cell_images: torch.Tensor, cell_labels: torch.Tensor
    ) -> List[torch.Tensor]:
        """Per-digit-class satisfiability via pMeanError."""
        digit_nn = self.registry["digit"].network
        p = self.config.pmean_p

        flat_images = cell_images.view(-1, 28, 28).to(self.device)
        flat_labels = cell_labels.view(-1).to(self.device)
        all_probs = digit_nn(flat_images)

        sats = []
        for d in range(self.config.num_digits):
            mask = flat_labels == d
            if mask.sum() == 0:
                sats.append(torch.tensor(1.0, device=self.device))
                continue
            target_probs = all_probs[mask, d]
            sats.append(self._pmean_error(target_probs, p))
        return sats

    def get_digit_predictions(self, cell_images: torch.Tensor) -> torch.Tensor:
        """Run digit network, return softmax probs. Shape: (N, num_digits)."""
        digit_nn = self.registry["digit"].network
        if cell_images.dim() == 3:
            cell_images = cell_images.unsqueeze(0)
        flat = cell_images.view(-1, 28, 28).to(self.device)
        return digit_nn(flat)

    # ----------------------------------------------------------------
    # Shortcut forward
    # ----------------------------------------------------------------

    def forward_shortcut(
        self,
        name: str,
        images: torch.Tensor,
        *,
        group_index: Optional[int] = None,
        grid_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.shared_module is not None:
            if name == "valid_puzzle":
                assert grid_image is not None, "shared backbone requires grid_image for valid_puzzle"
                return self.shared_module.forward_puzzle(grid_image)
            gtype = name[len("valid_"):]  # "row", "col", "box"
            assert grid_image is not None and group_index is not None, (
                "shared backbone requires grid_image and group_index for group shortcuts"
            )
            return self.shared_module.forward_group(grid_image, gtype, group_index)
        net = self.registry[name].network
        return net(images.to(self.device))

    # ----------------------------------------------------------------
    # Dual loss -> scalar target -> MSE
    # ----------------------------------------------------------------

    @staticmethod
    def dual_loss_to_target(
        lower: torch.Tensor,
        upper: torch.Tensor,
        alpha: float = 1.0,
        beta: float = 0.5,
    ) -> torch.Tensor:
        """Transform Reasoner [lower, upper] into a scalar target in [0, 1]."""
        dual = (alpha * (1.0 - lower) + beta * (upper - lower)) / (alpha + beta)
        return 1.0 - dual

    def shortcut_train_target(
        self, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        """Reasoner-teacher → shortcut MSE target.

        Switches between dual-loss (compresses to [β/(α+β), 1]) and midpoint
        (raw, in [0, 1]) based on ``config.shortcut_direct_target``. The
        midpoint form is the natural target for LukAnd fusion: a shortcut
        trained against r outputs p ≈ r, which can be fed back as q = p
        without inversion.
        """
        if self.config.shortcut_direct_target:
            return (lower + upper) * 0.5
        return self.dual_loss_to_target(
            lower, upper, self.config.alpha, self.config.beta
        )

    @staticmethod
    def pmean(losses: List[torch.Tensor], p: float = 2.0) -> torch.Tensor:
        """Generalized power mean of loss values, all assumed in [0,1]."""
        stacked = torch.stack(losses)
        return torch.pow(torch.mean(torch.pow(stacked.clamp(min=0.0), p)), 1.0 / p)

    # ----------------------------------------------------------------
    # Stage-specific loss composition
    # ----------------------------------------------------------------

    def compute_stage1_loss(
        self, cell_images: torch.Tensor, cell_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 1: pMean of (1 - sat_d) for each digit class."""
        if self.config.grounder_use_ltntorch:
            return digit_rehearsal_loss_ltntorch(
                cell_images,
                cell_labels,
                self.registry["digit"].network,
                self.config.pmean_p,
                self.device,
                self.config.num_digits,
            )
        sats = self.compute_digit_satisfiabilities(cell_images, cell_labels)
        losses = [1.0 - s for s in sats]
        total = self.pmean(losses, self.config.pmean_p)
        metrics = {f"digit_sat_{i}": sats[i].item() for i in range(len(sats))}
        metrics["stage1_loss"] = total.item()
        return total, metrics

    def _compute_shortcut_mse_losses(
        self,
        row_images: torch.Tensor,
        col_images: torch.Tensor,
        box_images: torch.Tensor,
        reasoner_bounds: Dict[str, torch.Tensor],
        metrics: Dict[str, float],
    ) -> List[torch.Tensor]:
        """MSE losses for shortcut networks against Reasoner-derived targets."""
        losses: List[torch.Tensor] = []
        ps = self.config.puzzle_size
        alpha = self.config.alpha
        beta = self.config.beta

        for group_name, images, prefix in [
            ("valid_row", row_images, "row"),
            ("valid_col", col_images, "col"),
            ("valid_box", box_images, "box"),
        ]:
            if group_name not in self.registry:
                continue
            for k in range(ps):
                key = f"{prefix}_{k}"
                if key not in reasoner_bounds:
                    continue
                bounds = reasoner_bounds[key]
                lower = bounds[:, 0]
                upper = bounds[:, 1]
                target = self.shortcut_train_target(lower, upper)

                group_input = images[:, k]
                pred = self.forward_shortcut(group_name, group_input).squeeze(-1)
                mse = ((pred - target) ** 2).mean()
                losses.append(mse)
                metrics[f"shortcut_mse_{key}"] = mse.item()
                metrics[f"shortcut_target_{key}"] = target.mean().item()
                metrics[f"shortcut_pred_{key}"] = pred.mean().item()

        return losses

    def compute_stage3_loss(
        self,
        cell_images: torch.Tensor,
        cell_labels: torch.Tensor,
        row_images: torch.Tensor,
        col_images: torch.Tensor,
        box_images: torch.Tensor,
        reasoner_bounds: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 3: pMean of digit rehearsal + shortcut MSE losses."""
        digit_sats = self.compute_digit_satisfiabilities(cell_images, cell_labels)
        losses = [1.0 - s for s in digit_sats]
        metrics = {
            f"digit_sat_{i}": digit_sats[i].item() for i in range(len(digit_sats))
        }

        shortcut_losses = self._compute_shortcut_mse_losses(
            row_images, col_images, box_images, reasoner_bounds, metrics
        )
        losses.extend(shortcut_losses)

        total = (
            ltn_pmean_aggregate(losses, self.config.pmean_p)
            if self.config.grounder_use_ltntorch
            else self.pmean(losses, self.config.pmean_p)
        )
        metrics["stage3_loss"] = total.item()
        return total, metrics

    def compute_stage5_loss(
        self,
        cell_images: torch.Tensor,
        cell_labels: torch.Tensor,
        row_images: torch.Tensor,
        col_images: torch.Tensor,
        box_images: torch.Tensor,
        grid_image: torch.Tensor,
        reasoner_bounds: Dict[str, torch.Tensor],
        puzzle_labels_gt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 5: digit rehearsal + live re-eval shortcuts + puzzle shortcut MSE."""
        # Stage-5 grounder (student) ablations: decide which term families to include.
        include_digit_rehearsal = False
        include_group_shortcuts = False
        include_puzzle_shortcut = False
        if self.config.stage5_loss_terms == "full":
            include_digit_rehearsal = True
            include_group_shortcuts = True
            include_puzzle_shortcut = True
        elif self.config.stage5_loss_terms == "puzzle_only":
            include_digit_rehearsal = False
            include_group_shortcuts = False
            include_puzzle_shortcut = True
        else:
            raise ValueError(
                f"Unknown stage5_loss_terms={self.config.stage5_loss_terms!r}; "
                "expected full|puzzle_only"
            )

        losses: List[torch.Tensor] = []
        metrics: Dict[str, float] = {}

        if include_digit_rehearsal:
            digit_sats = self.compute_digit_satisfiabilities(cell_images, cell_labels)
            losses.extend([1.0 - s for s in digit_sats])
            metrics.update(
                {f"digit_sat_{i}": digit_sats[i].item() for i in range(len(digit_sats))}
            )

        if include_group_shortcuts:
            shortcut_losses = self._compute_shortcut_mse_losses(
                row_images,
                col_images,
                box_images,
                reasoner_bounds,
                metrics,
            )
            losses.extend(shortcut_losses)

        if include_puzzle_shortcut:
            puzzle_pred = self.forward_shortcut("valid_puzzle", grid_image).squeeze(-1)
            if puzzle_labels_gt is not None:
                # T1b: supervise puzzle head directly with ground-truth labels via BCE.
                puzzle_loss = F.binary_cross_entropy(
                    puzzle_pred, puzzle_labels_gt.float(), reduction="mean"
                )
                metrics["shortcut_bce_puzzle"] = puzzle_loss.item()
                metrics["shortcut_pred_puzzle"] = puzzle_pred.mean().item()
            elif "puzzle" in reasoner_bounds:
                bounds = reasoner_bounds["puzzle"]
                target = self.shortcut_train_target(bounds[:, 0], bounds[:, 1])
                puzzle_loss = ((puzzle_pred - target) ** 2).mean()
                metrics["shortcut_mse_puzzle"] = puzzle_loss.item()
                metrics["shortcut_target_puzzle"] = target.mean().item()
                metrics["shortcut_pred_puzzle"] = puzzle_pred.mean().item()
            else:
                puzzle_loss = None
            if puzzle_loss is not None:
                losses.append(puzzle_loss)

        # If upstream networks are frozen, many loss terms become constants
        # (no gradient). To avoid gradient dilution, aggregate only trainable
        # losses that actually require gradients.
        trainable_losses = [l for l in losses if l.requires_grad]
        if not trainable_losses:
            # Nothing requires gradients (should only happen in degenerate eval-like runs).
            total = losses[0] if losses else torch.tensor(0.0, device=self.device)
        else:
            agg = self.config.stage5_loss_aggregate
            if agg == "pmean":
                total = (
                    ltn_pmean_aggregate(trainable_losses, self.config.pmean_p)
                    if self.config.grounder_use_ltntorch
                    else self.pmean(trainable_losses, self.config.pmean_p)
                )
            elif agg == "mean":
                total = torch.mean(torch.stack(trainable_losses))
            elif agg == "max":
                total = torch.amax(torch.stack(trainable_losses))
            else:
                raise ValueError(
                    f"Unknown stage5_loss_aggregate={agg!r}; expected pmean|mean|max"
                )
        metrics["stage5_loss"] = total.item()
        return total, metrics

    def _digit_sats_from_logits(
        self, logits_flat: torch.Tensor, labels_flat: torch.Tensor
    ) -> List[torch.Tensor]:
        """Compute per-digit-class pMeanError satisfiability from flat logits."""
        probs = F.softmax(logits_flat, dim=-1)
        p = self.config.pmean_p
        sats = []
        for d in range(self.config.num_digits):
            mask = labels_flat == d
            if mask.sum() == 0:
                sats.append(torch.tensor(1.0, device=self.device))
                continue
            target_probs = probs[mask, d]
            sats.append(self._pmean_error(target_probs, p))
        return sats

    def _shortcut_mse_losses_from_group_probs(
        self,
        group_probs: Dict[str, torch.Tensor],
        reasoner_bounds: Dict[str, torch.Tensor],
        metrics: Dict[str, float],
    ) -> List[torch.Tensor]:
        """MSE shortcut losses from already-computed per-group probabilities.

        ``group_probs`` keyed by ``"{gtype}_{k}"`` with values ``(B,)``.
        """
        losses: List[torch.Tensor] = []
        for key, pred in group_probs.items():
            if key not in reasoner_bounds:
                continue
            bounds = reasoner_bounds[key]
            target = self.shortcut_train_target(bounds[:, 0], bounds[:, 1])
            mse = ((pred - target) ** 2).mean()
            losses.append(mse)
            metrics[f"shortcut_mse_{key}"] = mse.item()
            metrics[f"shortcut_target_{key}"] = target.mean().item()
            metrics[f"shortcut_pred_{key}"] = pred.mean().item()
        return losses

    def compute_stage3_loss_shared(
        self,
        grid_image: torch.Tensor,
        cell_labels: torch.Tensor,
        reasoner_bounds: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 3 loss for shared-backbone mode.

        Args:
            grid_image:  (B, 112, 112) full puzzle grid
            cell_labels: (B, ps*ps) or (B, ps, ps) integer digit labels
            reasoner_bounds: Reasoner interval bounds as teacher targets
        """
        assert self.shared_module is not None
        ps = self.config.puzzle_size
        metrics: Dict[str, float] = {}
        losses: List[torch.Tensor] = []

        # Digit rehearsal via shared backbone logits.
        logits_all = self.shared_module.forward_digit_logits(grid_image)  # (B, ps*ps, nd)
        B, N, nd = logits_all.shape
        logits_flat = logits_all.reshape(B * N, nd)
        labels_flat = cell_labels.reshape(B * N).long().to(self.device)
        digit_sats = self._digit_sats_from_logits(logits_flat, labels_flat)
        losses.extend([1.0 - s for s in digit_sats])
        metrics.update({f"digit_sat_{i}": digit_sats[i].item() for i in range(len(digit_sats))})

        # Shortcut MSE via shared backbone group outputs (single backbone pass).
        group_probs_raw = self.shared_module.forward_all_groups(grid_image)
        group_probs = {k: v.squeeze(-1) for k, v in group_probs_raw.items()}
        shortcut_losses = self._shortcut_mse_losses_from_group_probs(
            group_probs, reasoner_bounds, metrics
        )
        losses.extend(shortcut_losses)

        total = (
            ltn_pmean_aggregate(losses, self.config.pmean_p)
            if self.config.grounder_use_ltntorch
            else self.pmean(losses, self.config.pmean_p)
        )
        metrics["stage3_loss"] = total.item()
        return total, metrics

    def compute_stage5_loss_shared(
        self,
        grid_image: torch.Tensor,
        cell_labels: torch.Tensor,
        reasoner_bounds: Dict[str, torch.Tensor],
        puzzle_labels_gt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Stage 5 loss for shared-backbone mode.

        Args:
            grid_image:  (B, 112, 112) full puzzle grid
            cell_labels: (B, ps*ps) or (B, ps, ps) integer digit labels
            reasoner_bounds: Reasoner interval bounds as teacher targets
            puzzle_labels_gt: Optional GT puzzle labels for T1b BCE supervision
        """
        assert self.shared_module is not None

        include_digit_rehearsal = False
        include_group_shortcuts = False
        include_puzzle_shortcut = False
        if self.config.stage5_loss_terms == "full":
            include_digit_rehearsal = True
            include_group_shortcuts = True
            include_puzzle_shortcut = True
        elif self.config.stage5_loss_terms == "puzzle_only":
            include_puzzle_shortcut = True
        else:
            raise ValueError(
                f"Unknown stage5_loss_terms={self.config.stage5_loss_terms!r}; "
                "expected full|puzzle_only"
            )

        losses: List[torch.Tensor] = []
        metrics: Dict[str, float] = {}

        if include_digit_rehearsal:
            logits_all = self.shared_module.forward_digit_logits(grid_image)
            B, N, nd = logits_all.shape
            logits_flat = logits_all.reshape(B * N, nd)
            labels_flat = cell_labels.reshape(B * N).long().to(self.device)
            digit_sats = self._digit_sats_from_logits(logits_flat, labels_flat)
            losses.extend([1.0 - s for s in digit_sats])
            metrics.update({f"digit_sat_{i}": digit_sats[i].item() for i in range(len(digit_sats))})

        if include_group_shortcuts:
            group_probs_raw = self.shared_module.forward_all_groups(grid_image)
            group_probs = {k: v.squeeze(-1) for k, v in group_probs_raw.items()}
            shortcut_losses = self._shortcut_mse_losses_from_group_probs(
                group_probs, reasoner_bounds, metrics
            )
            losses.extend(shortcut_losses)

        if include_puzzle_shortcut:
            puzzle_pred = self.shared_module.forward_puzzle(grid_image).squeeze(-1)
            if puzzle_labels_gt is not None:
                puzzle_loss = F.binary_cross_entropy(
                    puzzle_pred, puzzle_labels_gt.float(), reduction="mean"
                )
                metrics["shortcut_bce_puzzle"] = puzzle_loss.item()
                metrics["shortcut_pred_puzzle"] = puzzle_pred.mean().item()
            elif "puzzle" in reasoner_bounds:
                bounds = reasoner_bounds["puzzle"]
                target = self.shortcut_train_target(bounds[:, 0], bounds[:, 1])
                puzzle_loss = ((puzzle_pred - target) ** 2).mean()
                metrics["shortcut_mse_puzzle"] = puzzle_loss.item()
                metrics["shortcut_target_puzzle"] = target.mean().item()
                metrics["shortcut_pred_puzzle"] = puzzle_pred.mean().item()
            else:
                puzzle_loss = None
            if puzzle_loss is not None:
                losses.append(puzzle_loss)

        trainable_losses = [l for l in losses if l.requires_grad]
        if not trainable_losses:
            total = losses[0] if losses else torch.tensor(0.0, device=self.device)
        else:
            agg = self.config.stage5_loss_aggregate
            if agg == "pmean":
                total = (
                    ltn_pmean_aggregate(trainable_losses, self.config.pmean_p)
                    if self.config.grounder_use_ltntorch
                    else self.pmean(trainable_losses, self.config.pmean_p)
                )
            elif agg == "mean":
                total = torch.mean(torch.stack(trainable_losses))
            elif agg == "max":
                total = torch.amax(torch.stack(trainable_losses))
            else:
                raise ValueError(
                    f"Unknown stage5_loss_aggregate={agg!r}; expected pmean|mean|max"
                )
        metrics["stage5_loss"] = total.item()
        return total, metrics

    def state_dict(self) -> Dict[str, dict]:
        return {
            name: entry.network.state_dict()
            for name, entry in self.registry.items()
        }

    def load_state_dict(self, state: Dict[str, dict], strict: bool = True) -> Tuple[List[str], List[str]]:
        """Load nested state dict; returns (missing, unexpected) keys for nn.Module parity."""
        missing: List[str] = []
        unexpected: List[str] = []
        for name in self.registry:
            if name not in state:
                missing.append(name)
        for name, sd in state.items():
            if name in self.registry:
                self.registry[name].network.load_state_dict(sd, strict=strict)
            else:
                unexpected.append(name)
        return missing, unexpected
