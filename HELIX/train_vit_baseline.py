"""P5-5 Arm A-Baseline: ViT puzzle classifier (no Reasoner, no curriculum).

A ViT encoder + linear puzzle head trained directly with BCE on puzzle
valid/invalid labels. No digit supervision, no group supervision, no
Reasoner — pure neural baseline.

Decision rule: if this matches HELIX-ViT (Arm A) within 0.03 on
grounder_puzzle_accuracy, the Reasoner adds nothing on top of attention.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from HELIX.config import HELIXConfig
from HELIX.data.dataset import ViSudoDataset, resolve_visudo_data_dir
from HELIX.data.augment import AugmentedViSudoDataset
from HELIX.grounder.networks_vit import FullGridViTBackbone


class _ViTPuzzleClassifier(nn.Module):
    def __init__(
        self, embed_dim: int, num_blocks: int, num_heads: int, mlp_ratio: float, puzzle_size: int,
        attn_dropout: float = 0.0, mlp_dropout: float = 0.0, drop_path: float = 0.0,
    ):
        super().__init__()
        self.backbone = FullGridViTBackbone(
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            puzzle_size=puzzle_size,
            attn_dropout=attn_dropout,
            mlp_dropout=mlp_dropout,
            drop_path=drop_path,
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.ELU(), nn.Linear(128, 1)
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        _pre, _post, cls_post, _ps = self.backbone.forward_tokens(grid)
        return self.head(cls_post).squeeze(-1)  # logits (B,)


def _make_loader(config: HELIXConfig, split: str, shuffle: bool) -> DataLoader:
    resolved = resolve_visudo_data_dir(config.data_dir, getattr(config, "visudo_relative_root", ""))
    ds = ViSudoDataset(
        data_dir=resolved,
        split=split,
        puzzle_size=config.puzzle_size,
        path_must_contain=getattr(config, "visudo_split_path_must_contain", "") or "",
    )
    if split == "train" and bool(getattr(config, "augment_train", False)):
        ds = AugmentedViSudoDataset(
            ds,
            seed=config.seed if config.seed is not None else 0,
            relabel_digits=bool(getattr(config, "augment_relabel_digits", False)),
            prob=float(getattr(config, "augment_prob", 1.0)),
        )
    return DataLoader(ds, batch_size=config.batch_size, shuffle=shuffle, num_workers=0)


def _puzzle_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            grid = batch["grid_image"].to(device)
            label = batch["puzzle_label"].to(device).float()
            logits = model(grid)
            pred = (torch.sigmoid(logits) >= 0.5).float()
            correct += (pred == label).sum().item()
            total += label.numel()
    model.train()
    return correct / max(total, 1)


def train_vit_baseline(config: HELIXConfig) -> dict:
    """Run Arm A-Baseline. Returns a small dict of final metrics."""
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    if config.seed is not None:
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

    model = _ViTPuzzleClassifier(
        embed_dim=int(config.vit_embed_dim),
        num_blocks=int(config.vit_num_blocks),
        num_heads=int(config.vit_num_heads),
        mlp_ratio=float(config.vit_mlp_ratio),
        puzzle_size=config.puzzle_size,
        attn_dropout=float(getattr(config, "vit_attn_dropout", 0.0)),
        mlp_dropout=float(getattr(config, "vit_mlp_dropout", 0.0)),
        drop_path=float(getattr(config, "vit_drop_path", 0.0)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_loader = _make_loader(config, "train", shuffle=True)
    valid_loader = _make_loader(config, "valid", shuffle=False)
    test_loader = _make_loader(config, "test", shuffle=False)

    base_lr = float(config.baseline_vit_lr)
    use_adamw = bool(getattr(config, "vit_use_adamw", False))
    if use_adamw:
        optim = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            betas=(float(config.vit_beta1), float(config.vit_beta2)),
            weight_decay=float(config.vit_weight_decay),
        )
    else:
        optim = torch.optim.Adam(model.parameters(), lr=base_lr)
    bce = nn.BCEWithLogitsLoss()

    warmup_frac = float(getattr(config, "vit_warmup_frac", 0.0))
    cosine_on = bool(getattr(config, "vit_cosine_schedule", False))
    total_ep = int(config.baseline_vit_epochs)
    warmup_ep = max(1, int(warmup_frac * total_ep)) if warmup_frac > 0 else 0

    def _lr_at(epoch_1based: int) -> float:
        e = max(1, epoch_1based)
        if warmup_ep > 0 and e <= warmup_ep:
            return base_lr * (e / float(warmup_ep))
        if cosine_on:
            decay_e = e - warmup_ep
            decay_total = max(1, total_ep - warmup_ep)
            cos = 0.5 * (1.0 + math.cos(math.pi * decay_e / decay_total))
            return base_lr * cos
        return base_lr

    def _set_lr(epoch_1based: int) -> float:
        lr = _lr_at(epoch_1based)
        for g in optim.param_groups:
            g["lr"] = lr
        return lr

    run_name = config.run_name or "vit_baseline"
    use_wandb = bool(config.use_wandb)
    wandb_run = None
    if use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=config.project_name or "helix-investigation",
                name=run_name,
                config={
                    "arm": "A-Baseline (ViT-only)",
                    "vit_num_blocks": config.vit_num_blocks,
                    "vit_embed_dim": config.vit_embed_dim,
                    "vit_num_heads": config.vit_num_heads,
                    "seed": config.seed,
                    "data_dir": config.data_dir,
                    "puzzle_size": config.puzzle_size,
                    "n_params": n_params,
                },
            )
        except Exception as e:
            print(f"[vit_baseline] wandb init failed ({e}); continuing without logging.")
            use_wandb = False

    best_valid = -1.0
    best_epoch = -1
    best_test = 0.0
    epochs_since_improve = 0
    epochs = int(config.baseline_vit_epochs)
    patience = int(config.baseline_vit_patience)

    print(f"[vit_baseline] run={run_name} params={n_params:,} device={device} "
          f"epochs={epochs} patience={patience} blocks={config.vit_num_blocks}")

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        cur_lr = _set_lr(epoch)
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            grid = batch["grid_image"].to(device)
            label = batch["puzzle_label"].to(device).float()
            logits = model(grid)
            loss = bce(logits, label)
            optim.zero_grad()
            loss.backward()
            if config.grad_clip and config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optim.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)

        valid_acc = _puzzle_accuracy(model, valid_loader, device)
        test_acc = _puzzle_accuracy(model, test_loader, device)

        improved = valid_acc > best_valid + 1e-4
        if improved:
            best_valid = valid_acc
            best_test = test_acc
            best_epoch = epoch
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if use_wandb and wandb_run is not None:
            import wandb
            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_acc": valid_acc,
                "test_acc": test_acc,
                "best_valid_acc": best_valid,
                "best_test_acc": best_test,
            })

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(f"  ep{epoch:3d}  lr={cur_lr:.2e}  loss={train_loss:.4f}  valid={valid_acc:.4f}  test={test_acc:.4f}  "
                  f"best_valid={best_valid:.4f}@ep{best_epoch}  no_improve={epochs_since_improve}")

        if epochs_since_improve >= patience and epoch >= 20:
            print(f"  early stop: no valid improvement for {patience} epochs (epoch {epoch}).")
            break

    elapsed = time.time() - t0
    print(f"[vit_baseline] done: best_valid={best_valid:.4f}@ep{best_epoch}  "
          f"test_at_best={best_test:.4f}  elapsed={elapsed/60:.1f}min")

    # Print canonical metric lines so existing log-extractors find them.
    print(f"grounder_puzzle_accuracy: {best_test:.4f}")
    print(f"reasoner_puzzle_accuracy: {best_test:.4f}")  # no reasoner; reuse for parity.

    summary = {
        "arm": "A-Baseline",
        "best_valid_acc": best_valid,
        "test_acc_at_best_valid": best_test,
        "best_epoch": best_epoch,
        "elapsed_min": elapsed / 60.0,
        "n_params": n_params,
    }
    if use_wandb and wandb_run is not None:
        import wandb
        wandb.run.summary.update({
            "grounder_puzzle_accuracy": best_test,
            "reasoner_puzzle_accuracy": best_test,
            **summary,
        })
        wandb.finish()
    return summary
