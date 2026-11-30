"""ViT-based shared backbone for the Grounder (P5-5 ablation).

Three usage modes (see shortcut_direct_target_ablation companion + P5-5 design doc):
- Arm C (HELIX-Minimal): FullGridViTBackbone(num_blocks=0) — patch embed only,
  no attention. Heads are linear/mean-pool over patch tokens. Tests whether the
  HELIX methodology carries the result with a commodity encoder.
- Arm A-pre / A-post (HELIX-ViT): FullGridViTBackbone(num_blocks>0). Digit head
  reads from pre-attention tokens (A-pre) or post-attention tokens (A-post).
- Arm A-Baseline (ViT-Only): see HELIX.train_vit_baseline — uses
  FullGridViTBackbone + CLS-puzzle-head directly with BCE, no Reasoner or
  curriculum.

Architecture: patch embed Conv(k=28, s=28) → +2D sinusoidal pos → optional
[CLS] token → L pre-norm transformer blocks → linear/mean-pool heads.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_pos_embed_2d(ps: int, dim: int, device: torch.device) -> torch.Tensor:
    """Standard 2-D sinusoidal positional embedding. Returns (ps*ps, dim)."""
    if dim % 4 != 0:
        raise ValueError(f"sinusoidal_pos_embed_2d requires dim % 4 == 0, got dim={dim}")
    d_each = dim // 2  # half for row, half for col
    omega = torch.arange(d_each // 2, device=device, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (omega / (d_each // 2)))

    grid_r = torch.arange(ps, device=device, dtype=torch.float32)
    grid_c = torch.arange(ps, device=device, dtype=torch.float32)
    rows, cols = torch.meshgrid(grid_r, grid_c, indexing="ij")  # (ps, ps)
    rows = rows.reshape(-1)  # (ps*ps,)
    cols = cols.reshape(-1)

    rr = rows[:, None] * omega[None, :]  # (ps*ps, d_each//2)
    cc = cols[:, None] * omega[None, :]
    row_emb = torch.cat([rr.sin(), rr.cos()], dim=-1)  # (ps*ps, d_each)
    col_emb = torch.cat([cc.sin(), cc.cos()], dim=-1)
    return torch.cat([row_emb, col_emb], dim=-1)  # (ps*ps, dim)


class _DropPath(nn.Module):
    """Stochastic depth (per-sample residual drop). Skips the residual branch with prob=p."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        keep = 1.0 - self.p
        mask_shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        mask = torch.bernoulli(torch.full(mask_shape, keep, device=x.device, dtype=x.dtype))
        return x * mask / keep


class _ViTBlock(nn.Module):
    """Pre-norm transformer block with MLP dropout and stochastic depth."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(mlp_dropout),
        )
        self.drop_path = _DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class FullGridViTBackbone(nn.Module):
    """Patch-embed + optional L transformer blocks.

    Output of forward(grid) is the standard (B, D, ps, ps) tensor that matches
    the FullGridBackboneA/B interface, so the existing shared module code path
    can consume it. For the ViT-specific shared module we expose forward_tokens
    which returns (pre_tokens, post_tokens, cls_post) so heads can choose.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_blocks: int = 0,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        puzzle_size: int = 4,
        patch_size: int = 28,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        if embed_dim % 4 != 0:
            raise ValueError(f"embed_dim must be divisible by 4 for 2D sin pos, got {embed_dim}")
        self.out_channels = embed_dim
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.patch_size = patch_size

        self.patch_embed = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.cls_token, std=0.02)

        # Linearly increasing drop_path schedule per ViT convention.
        dpr = [drop_path * float(i) / max(num_blocks - 1, 1) for i in range(num_blocks)]
        self.blocks = nn.ModuleList([
            _ViTBlock(
                embed_dim, num_heads, mlp_ratio,
                attn_dropout=attn_dropout, mlp_dropout=mlp_dropout, drop_path=dpr[i],
            )
            for i in range(num_blocks)
        ])
        self.norm_out = nn.LayerNorm(embed_dim)

    def _patchify(self, grid: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if grid.dim() == 3:
            grid = grid.unsqueeze(1)
        x = self.patch_embed(grid)  # (B, D, ps, ps)
        b, d, h, w = x.shape
        if h != w:
            raise ValueError(f"Expected square feature map, got {(h, w)}")
        ps = h
        return x.flatten(2).transpose(1, 2), ps  # (B, ps*ps, D), ps

    def forward_tokens(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Returns (pre_tokens, post_tokens, cls_post, ps).

        pre_tokens: (B, ps*ps, D) — just patch embed output (no pos embed, no attn).
        post_tokens: (B, ps*ps, D) — after pos embed + L transformer blocks + norm.
        cls_post:    (B, D)        — CLS token after L blocks + norm.
        """
        tokens_pre, ps = self._patchify(grid)
        b = tokens_pre.shape[0]
        pos = _sinusoidal_pos_embed_2d(ps, self.embed_dim, tokens_pre.device)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens_pre + pos.unsqueeze(0)], dim=1)  # (B, 1+ps*ps, D)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_out(x)
        cls_post = x[:, 0]
        post = x[:, 1:]
        return tokens_pre, post, cls_post, ps

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """Return post-attention features in (B, D, ps, ps) layout for legacy callers."""
        _, post, _, ps = self.forward_tokens(grid)
        b, n, d = post.shape
        return post.transpose(1, 2).reshape(b, d, ps, ps)


class FullGridViTSharedModule(nn.Module):
    """ViT-aware shared module with the same interface as FullGridSharedModule.

    Differences vs the CNN version:
    - Digit head can read pre-attention OR post-attention tokens (digit_head_position).
    - Group heads always read post-attention tokens (mean-pool over group cells).
    - Puzzle head always reads the post-attention [CLS] token (no positional
      embedding on the puzzle head — CLS already aggregates).
    """

    def __init__(
        self,
        backbone: FullGridViTBackbone,
        num_digits: int,
        puzzle_size: int,
        digit_head_position: str = "pre",
    ):
        super().__init__()
        if digit_head_position not in ("pre", "post"):
            raise ValueError(
                f"digit_head_position must be 'pre' or 'post', got {digit_head_position!r}"
            )
        self.backbone = backbone
        self.num_digits = num_digits
        self.puzzle_size = puzzle_size
        self.digit_head_position = digit_head_position
        D = backbone.embed_dim

        self.digit_head = nn.Sequential(
            nn.Linear(D, 64),
            nn.ELU(),
            nn.Linear(64, num_digits),
        )

        self.group_heads: Optional[nn.ModuleDict] = None
        self.puzzle_head: Optional[nn.Module] = None
        # Kept for parity with FullGridSharedModule (unused for ViT puzzle head).
        self.puzzle_pos_embed: Optional[nn.Parameter] = None

        self._build_group_indices(puzzle_size)

    def _build_group_indices(self, ps: int) -> None:
        bs = int(ps ** 0.5)
        self._row_indices = [[r * ps + c for c in range(ps)] for r in range(ps)]
        self._col_indices = [[r * ps + c for r in range(ps)] for c in range(ps)]
        box_list = []
        for b in range(ps):
            br = (b // bs) * bs
            bc = (b % bs) * bs
            box_list.append(
                [(br + di) * ps + (bc + dj) for di in range(bs) for dj in range(bs)]
            )
        self._box_indices = box_list

    def add_group_heads(self, device: torch.device) -> None:
        D = self.backbone.embed_dim
        self.group_heads = nn.ModuleDict({
            "row": nn.Sequential(nn.Linear(D, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()),
            "col": nn.Sequential(nn.Linear(D, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()),
            "box": nn.Sequential(nn.Linear(D, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()),
        }).to(device)

    def add_puzzle_head(self, device: torch.device) -> None:
        D = self.backbone.embed_dim
        self.puzzle_head = nn.Sequential(
            nn.Linear(D, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()
        ).to(device)

    # ------------------------------------------------------------------
    # Public interface matching FullGridSharedModule
    # ------------------------------------------------------------------

    def forward_backbone(self, grid: torch.Tensor) -> torch.Tensor:
        return self.backbone(grid)  # (B, D, ps, ps) post-attention

    def forward_digit_logits(self, grid: torch.Tensor) -> torch.Tensor:
        pre, post, _cls, _ps = self.backbone.forward_tokens(grid)
        tokens = pre if self.digit_head_position == "pre" else post
        return self.digit_head(tokens)  # (B, ps*ps, num_digits)

    def forward_digit(self, grid: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_digit_logits(grid), dim=-1)

    def _group_mean_features(self, post_tokens: torch.Tensor, group_type: str, k: int) -> torch.Tensor:
        if group_type == "row":
            idx = self._row_indices[k]
        elif group_type == "col":
            idx = self._col_indices[k]
        else:
            idx = self._box_indices[k]
        return post_tokens[:, idx, :].mean(dim=1)  # (B, D)

    def forward_group(self, grid: torch.Tensor, group_type: str, k: int) -> torch.Tensor:
        if self.group_heads is None:
            raise RuntimeError("Group heads not initialised — call add_group_heads first.")
        _pre, post, _cls, _ps = self.backbone.forward_tokens(grid)
        feat = self._group_mean_features(post, group_type, k)
        return self.group_heads[group_type](feat)

    def forward_all_groups(self, grid: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.group_heads is None:
            raise RuntimeError("Group heads not initialised — call add_group_heads first.")
        _pre, post, _cls, _ps = self.backbone.forward_tokens(grid)
        result: Dict[str, torch.Tensor] = {}
        ps = self.puzzle_size
        for gtype in ("row", "col", "box"):
            for k in range(ps):
                feat = self._group_mean_features(post, gtype, k)
                result[f"{gtype}_{k}"] = self.group_heads[gtype](feat)
        return result

    def forward_puzzle(self, grid: torch.Tensor) -> torch.Tensor:
        if self.puzzle_head is None:
            raise RuntimeError("Puzzle head not initialised — call add_puzzle_head first.")
        _pre, _post, cls_post, _ps = self.backbone.forward_tokens(grid)
        return self.puzzle_head(cls_post)
