"""Neural network modules for the HELIX Grounder.

Each network learns a perceptual grounding: mapping raw pixel inputs to
symbolic outputs. Networks are introduced at different stages and all
remain unfrozen to allow higher-level feedback to refine base perception.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_mlp(
    input_size: int,
    hidden_sizes: Tuple[int, ...],
    output_size: int,
    final_activation: str = "softmax",
) -> nn.Sequential:
    layers = []
    prev = input_size
    for h in hidden_sizes:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, output_size))
    if final_activation == "sigmoid":
        layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


class DigitNN(nn.Module):
    """Shared CNN for digit classification.

    Input: (batch, 28, 28) single cell image
    Output: (batch, num_digits) softmax probabilities
    """

    def __init__(
        self,
        num_digits: int = 4,
        hidden_sizes: Tuple[int, ...] = (256, 128),
        arch: str = "default",
    ):
        super().__init__()
        self.num_digits = num_digits
        self.arch = arch
        if arch == "lenet":
            # LeNet-style: conv5/pool2/conv5/pool2 gives 20x4x4 => 320 features.
            self.conv = nn.Sequential(
                nn.Conv2d(1, 10, 5),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(10, 20, 5),
                nn.MaxPool2d(2, 2),
            )
            self.fc = nn.Sequential(
                nn.Linear(320, 50),
                nn.ReLU(),
                nn.Linear(50, num_digits),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.ELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ELU(),
                nn.MaxPool2d(2),
            )
            conv_out = 32 * 7 * 7
            self.fc = _build_mlp(
                conv_out, hidden_sizes, num_digits, final_activation=None
            )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-softmax logits (batch, num_digits) for calibration / NLL."""
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(x), dim=-1)


class DigitWithSymbolProjection(nn.Module):
    """10 MNIST-class logits fused to ``num_symbols`` Sudoku symbol logits.

    Forward returns a row-stochastic (B, num_symbols) tensor suitable for the
    Reasoner, which stays ``num_symbols``-way (typically 4 for 4×4).
    """

    def __init__(
        self,
        num_symbols: int = 4,
        hidden_sizes: Tuple[int, ...] = (256, 128),
        arch: str = "default",
        num_mnist_classes: int = 10,
        proj_learnable: bool = True,
    ):
        super().__init__()
        self.num_symbols = num_symbols
        self.num_mnist_classes = num_mnist_classes
        self.backbone = DigitNN(
            num_digits=num_mnist_classes,
            hidden_sizes=hidden_sizes,
            arch=arch,
        )
        self.proj = nn.Linear(num_mnist_classes, num_symbols, bias=False)
        if not proj_learnable:
            self.proj.weight.requires_grad_(False)
        nn.init.uniform_(self.proj.weight, 0.02, 0.08)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        z_mnist = self.backbone.forward_logits(x)
        return self.proj(z_mnist)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(x), dim=-1)


class ValidRowNN(nn.Module):
    """Shortcut network for row validity.

    Input: (batch, 28, 112) flattened row of 4 cells
    Output: (batch, 1) sigmoid probability of valid row
    """

    def __init__(self, puzzle_size: int = 4, hidden_sizes: Tuple[int, ...] = (512, 256)):
        super().__init__()
        input_size = 28 * (28 * puzzle_size)
        self.net = _build_mlp(input_size, hidden_sizes, 1, final_activation="sigmoid")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


class ValidColNN(nn.Module):
    """Shortcut network for column validity.

    Input: (batch, 112, 28) flattened column of 4 cells
    Output: (batch, 1) sigmoid probability of valid column
    """

    def __init__(self, puzzle_size: int = 4, hidden_sizes: Tuple[int, ...] = (512, 256)):
        super().__init__()
        input_size = (28 * puzzle_size) * 28
        self.net = _build_mlp(input_size, hidden_sizes, 1, final_activation="sigmoid")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


class ValidBoxNN(nn.Module):
    """Shortcut network for 2x2 box validity.

    Input: (batch, 56, 56) flattened 2x2 box of cells
    Output: (batch, 1) sigmoid probability of valid box
    """

    def __init__(self, puzzle_size: int = 4, hidden_sizes: Tuple[int, ...] = (512, 256)):
        super().__init__()
        box_side = int(puzzle_size ** 0.5)
        input_size = (28 * box_side) * (28 * box_side)
        self.net = _build_mlp(input_size, hidden_sizes, 1, final_activation="sigmoid")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


class _RRNValidityHead(nn.Module):
    """Shared RRN-style validity head over a small cell graph.

    Input:  (batch, num_nodes, 28, 28)
    Output: (batch, 1) sigmoid validity probability
    """

    def __init__(
        self,
        num_nodes: int,
        hidden_size: int,
        steps: int,
        adjacency: str = "full",
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_size = hidden_size
        self.steps = steps

        self.cell_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.cell_proj = nn.Linear(32 * 7 * 7, hidden_size)

        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.readout = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

        if adjacency == "full":
            adj = torch.ones((num_nodes, num_nodes), dtype=torch.float32)
        elif adjacency == "self":
            adj = torch.eye(num_nodes, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown adjacency={adjacency!r}; expected 'full' or 'self'")

        # Persist as a buffer so it moves with the module's device.
        self.register_buffer("adjacency", adj, persistent=False)

    def forward(self, cell_images: torch.Tensor) -> torch.Tensor:
        # cell_images: (B,N,28,28)
        if cell_images.dim() != 4:
            raise ValueError(
                f"Expected cell_images shape (B,N,28,28), got {tuple(cell_images.shape)}"
            )

        b, n, _, _ = cell_images.shape
        if n != self.num_nodes:
            raise ValueError(
                f"Expected num_nodes={self.num_nodes}, got n={n} (shape={tuple(cell_images.shape)})"
            )

        flat_cells = cell_images.view(b * n, 1, 28, 28)
        z = self.cell_encoder(flat_cells).view(b * n, -1)
        h = self.cell_proj(z).view(b, n, self.hidden_size)

        for _ in range(self.steps):
            h_i = h.unsqueeze(2).expand(b, n, n, self.hidden_size)
            h_j = h.unsqueeze(1).expand(b, n, n, self.hidden_size)
            pair = torch.cat([h_i, h_j], dim=-1)
            msgs = self.msg_mlp(pair) * self.adjacency.unsqueeze(0).unsqueeze(-1)

            # Average neighbor messages per node (avoid division by 0 for any adjacency variant).
            denom = self.adjacency.sum(dim=1).clamp(min=1.0).view(1, n, 1)
            agg = msgs.sum(dim=2) / denom

            h = self.gru(
                agg.reshape(-1, self.hidden_size),
                h.reshape(-1, self.hidden_size),
            ).view(b, n, self.hidden_size)

        global_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        return self.readout(torch.cat([global_pool, max_pool], dim=-1))


class ValidRowRRN(nn.Module):
    """Shortcut network for row validity using RRN message passing.

    Input:  (batch, 28, 28*puzzle_size)
    Output: (batch, 1) sigmoid probability of valid row
    """

    def __init__(
        self,
        puzzle_size: int = 4,
        hidden_size: int = 128,
        steps: int = 8,
        adjacency: str = "full",
    ):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.head = _RRNValidityHead(
            num_nodes=puzzle_size,
            hidden_size=hidden_size,
            steps=steps,
            adjacency=adjacency,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 28, 28*ps)
        if x.dim() != 3:
            raise ValueError(f"Expected (B,28,28*puzzle_size), got {tuple(x.shape)}")
        b, h, w = x.shape
        if h != 28 or w != 28 * self.puzzle_size:
            raise ValueError(f"Unexpected row image shape: {tuple(x.shape)}")
        cells = x.view(b, 28, self.puzzle_size, 28).permute(0, 2, 1, 3).contiguous()
        return self.head(cells)


class ValidColRRN(nn.Module):
    """Shortcut network for column validity using RRN message passing.

    Input:  (batch, 28*puzzle_size, 28)
    Output: (batch, 1) sigmoid probability of valid column
    """

    def __init__(
        self,
        puzzle_size: int = 4,
        hidden_size: int = 128,
        steps: int = 8,
        adjacency: str = "full",
    ):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.head = _RRNValidityHead(
            num_nodes=puzzle_size,
            hidden_size=hidden_size,
            steps=steps,
            adjacency=adjacency,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 28*ps, 28)
        if x.dim() != 3:
            raise ValueError(f"Expected (B,28*puzzle_size,28), got {tuple(x.shape)}")
        b, h, w = x.shape
        if w != 28 or h != 28 * self.puzzle_size:
            raise ValueError(f"Unexpected col image shape: {tuple(x.shape)}")
        cells = x.view(b, self.puzzle_size, 28, 28).contiguous()
        return self.head(cells)


class ValidBoxRRN(nn.Module):
    """Shortcut network for 2x2 box validity using RRN message passing.

    For puzzle_size=4, the input is a concatenated 2x2 box image (56x56),
    which we split back into 4 (28x28) cells before message passing.

    Input:  (batch, box_side*28, box_side*28)
    Output: (batch, 1) sigmoid probability of valid box
    """

    def __init__(
        self,
        puzzle_size: int = 4,
        hidden_size: int = 128,
        steps: int = 8,
        adjacency: str = "full",
    ):
        super().__init__()
        box_side = int(puzzle_size**0.5)
        if box_side * box_side != puzzle_size:
            raise ValueError(
                f"puzzle_size={puzzle_size} is not a perfect square; cannot build boxes"
            )
        self.puzzle_size = puzzle_size
        self.box_side = box_side
        self.head = _RRNValidityHead(
            num_nodes=puzzle_size,
            hidden_size=hidden_size,
            steps=steps,
            adjacency=adjacency,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, box_side*28, box_side*28)
        if x.dim() != 3:
            raise ValueError(f"Expected (B,H,W) box image, got {tuple(x.shape)}")
        b, h, w = x.shape
        expected = self.box_side * 28
        if h != expected or w != expected:
            raise ValueError(f"Unexpected box image shape: {tuple(x.shape)}")

        # Split into (box_side, box_side, 28, 28) then flatten to puzzle_size cells.
        cells = (
            x.view(b, self.box_side, 28, self.box_side, 28)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b, self.puzzle_size, 28, 28)
        )
        return self.head(cells)


class ValidPuzzleNN(nn.Module):
    """Shortcut network for full puzzle validity.

    Input: (batch, 112, 112) full 4x4 grid image
    Output: (batch, 1) sigmoid probability of valid puzzle
    """

    def __init__(self, puzzle_size: int = 4, hidden_sizes: Tuple[int, ...] = (512, 256)):
        super().__init__()
        # Use a small CNN to exploit the grid structure.
        # 112 -> 56 -> 28 -> 14 through 3 MaxPool2d(2) stages.
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),
        )
        # For puzzle_size=4, grid is 28*4=112, after 3 pools -> 14.
        conv_out = 64 * 14 * 14
        # Map conv features through the provided hidden_sizes.
        layers = []
        prev = conv_out
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ELU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() == 3:
            # (B,112,112) -> (B,1,112,112)
            x = x.unsqueeze(1)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.net(h)


class ValidPuzzleRRN(nn.Module):
    """RRN-style puzzle validity head over 4x4 cell graph.

    Input: (batch, 112, 112) full puzzle grid image
    Output: (batch, 1) sigmoid probability of valid puzzle
    """

    def __init__(self, puzzle_size: int = 4, hidden_size: int = 128, steps: int = 8):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.num_cells = puzzle_size * puzzle_size
        self.hidden_size = hidden_size
        self.steps = steps

        self.cell_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.cell_proj = nn.Linear(32 * 7 * 7, hidden_size)
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.readout = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ELU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

        adj = self._build_cell_adjacency(puzzle_size)
        # Buffer tracks module device automatically.
        self.register_buffer("adjacency", adj, persistent=False)

    @staticmethod
    def _build_cell_adjacency(puzzle_size: int) -> torch.Tensor:
        n = puzzle_size * puzzle_size
        adj = torch.zeros((n, n), dtype=torch.float32)
        box_side = int(puzzle_size**0.5)
        for i in range(n):
            r1, c1 = divmod(i, puzzle_size)
            for j in range(n):
                r2, c2 = divmod(j, puzzle_size)
                same_row = r1 == r2
                same_col = c1 == c2
                same_box = (r1 // box_side == r2 // box_side) and (
                    c1 // box_side == c2 // box_side
                )
                if same_row or same_col or same_box:
                    adj[i, j] = 1.0
        return adj

    def _split_grid_to_cells(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 28*ps, 28*ps) -> (B, ps*ps, 28, 28)
        b = x.shape[0]
        ps = self.puzzle_size
        x = x.view(b, ps, 28, ps, 28).permute(0, 1, 3, 2, 4).contiguous()
        return x.view(b, ps * ps, 28, 28)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        ps = self.puzzle_size
        if x.dim() != 3 or x.shape[1] != 28 * ps or x.shape[2] != 28 * ps:
            raise ValueError(
                f"Expected input shape (B, {28*ps}, {28*ps}) for puzzle_size={ps}, "
                f"got {tuple(x.shape)}"
            )

        b = x.shape[0]
        cells = self._split_grid_to_cells(x)
        flat_cells = cells.view(-1, 1, 28, 28)
        z = self.cell_encoder(flat_cells).view(b * self.num_cells, -1)
        h = self.cell_proj(z).view(b, self.num_cells, self.hidden_size)

        for _ in range(self.steps):
            h_i = h.unsqueeze(2).expand(b, self.num_cells, self.num_cells, self.hidden_size)
            h_j = h.unsqueeze(1).expand(b, self.num_cells, self.num_cells, self.hidden_size)
            pair = torch.cat([h_i, h_j], dim=-1)
            msgs = self.msg_mlp(pair) * self.adjacency.unsqueeze(0).unsqueeze(-1)
            agg = msgs.sum(dim=2) / self.adjacency.sum(dim=1).clamp(min=1.0).view(
                1, self.num_cells, 1
            )
            h = self.gru(
                agg.reshape(-1, self.hidden_size),
                h.reshape(-1, self.hidden_size),
            ).view(b, self.num_cells, self.hidden_size)

        global_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        out = self.readout(torch.cat([global_pool, max_pool], dim=-1))
        return out


class ValidPuzzleVSPCNN(nn.Module):
    """VSPC-style valid predicate head: per-cell LeNet features + board MLP head.

    For 4x4 puzzles this matches:
    - shared-style backbone per cell: conv5/pool2/conv5/pool2 -> 320 features
    - valid head: 5120 -> 320 -> 1 (sigmoid)
    """

    def __init__(self, puzzle_size: int = 4):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.num_cells = puzzle_size * puzzle_size
        self.cell_backbone = nn.Sequential(
            nn.Conv2d(1, 10, 5),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(10, 20, 5),
            nn.MaxPool2d(2, 2),
        )
        in_dim = self.num_cells * 320
        self.valid_head = nn.Sequential(
            nn.Linear(in_dim, 320),
            nn.ReLU(),
            nn.Linear(320, 1),
            nn.Sigmoid(),
        )

    def _split_grid_to_cells(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        ps = self.puzzle_size
        x = x.view(b, ps, 28, ps, 28).permute(0, 1, 3, 2, 4).contiguous()
        return x.view(b, ps * ps, 28, 28)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        ps = self.puzzle_size
        if x.dim() != 3 or x.shape[1] != 28 * ps or x.shape[2] != 28 * ps:
            raise ValueError(
                f"Expected input shape (B, {28*ps}, {28*ps}) for puzzle_size={ps}, "
                f"got {tuple(x.shape)}"
            )
        b = x.shape[0]
        cells = self._split_grid_to_cells(x).view(-1, 1, 28, 28)
        h = self.cell_backbone(cells).view(b, self.num_cells, 320).reshape(b, -1)
        return self.valid_head(h)


# ---------------------------------------------------------------------------
# Experiment 1: Lenet-width hierarchy (independent CNNs per level)
# ---------------------------------------------------------------------------

class _LeNetCellEncoder(nn.Module):
    """Reusable lenet-style per-cell encoder: Conv(k=5)×2 + MaxPool×2.

    For 28×28 input: 28→24→12→8→4, giving channels_2 × 4 × 4 features.
    Channels scale with predicate level: digit (10/20), group (20/40), puzzle (40/80).
    """

    def __init__(self, channels_1: int, channels_2: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels_1, 5),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(channels_1, channels_2, 5),
            nn.MaxPool2d(2, 2),
        )
        self.out_features = channels_2 * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.conv(x).flatten(1)


class _CNNGroupValidityHead(nn.Module):
    """Per-cell lenet encoder + mean pool + MLP head for group validity.

    Input:  (batch, num_nodes, 28, 28) — cells already split out
    Output: (batch, 1) sigmoid validity probability
    """

    def __init__(self, num_nodes: int, channels_1: int, channels_2: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.cell_encoder = _LeNetCellEncoder(channels_1, channels_2)
        feat = self.cell_encoder.out_features
        self.head = nn.Sequential(
            nn.Linear(feat, 128),
            nn.ELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, cell_images: torch.Tensor) -> torch.Tensor:
        b, n = cell_images.shape[:2]
        flat = cell_images.reshape(b * n, 1, 28, 28)
        features = self.cell_encoder(flat).reshape(b, n, -1).mean(dim=1)
        return self.head(features)


class ValidRowLeNetCNN(nn.Module):
    """Row validity: lenet per-cell (wider channels) + mean pool + head.

    Input:  (batch, 28, 28*puzzle_size)
    Output: (batch, 1) sigmoid probability
    """

    def __init__(self, puzzle_size: int = 4, channels_1: int = 20, channels_2: int = 40):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.head = _CNNGroupValidityHead(puzzle_size, channels_1, channels_2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w = x.shape
        cells = x.view(b, 28, self.puzzle_size, 28).permute(0, 2, 1, 3).contiguous()
        return self.head(cells)


class ValidColLeNetCNN(nn.Module):
    """Column validity: lenet per-cell + mean pool + head.

    Input:  (batch, 28*puzzle_size, 28)
    Output: (batch, 1) sigmoid probability
    """

    def __init__(self, puzzle_size: int = 4, channels_1: int = 20, channels_2: int = 40):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.head = _CNNGroupValidityHead(puzzle_size, channels_1, channels_2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        cells = x.view(b, self.puzzle_size, 28, 28).contiguous()
        return self.head(cells)


class ValidBoxLeNetCNN(nn.Module):
    """Box validity: lenet per-cell + mean pool + head.

    Input:  (batch, box_side*28, box_side*28)
    Output: (batch, 1) sigmoid probability
    """

    def __init__(self, puzzle_size: int = 4, channels_1: int = 20, channels_2: int = 40):
        super().__init__()
        self.puzzle_size = puzzle_size
        box_side = int(puzzle_size ** 0.5)
        self.box_side = box_side
        self.head = _CNNGroupValidityHead(puzzle_size, channels_1, channels_2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        bs = self.box_side
        ps = self.puzzle_size
        cells = x.view(b, bs, 28, bs, 28).permute(0, 1, 3, 2, 4).contiguous().view(b, ps, 28, 28)
        return self.head(cells)


class ValidPuzzleLeNetCNN(nn.Module):
    """Puzzle validity: deeper lenet per-cell (widest channels) + mean pool + head.

    Input:  (batch, 112, 112) full puzzle grid
    Output: (batch, 1) sigmoid probability

    Per-cell encoder uses channels_1/channels_2 = 40/80 (wider than group heads).
    """

    def __init__(self, puzzle_size: int = 4, channels_1: int = 40, channels_2: int = 80):
        super().__init__()
        self.puzzle_size = puzzle_size
        self.cell_encoder = _LeNetCellEncoder(channels_1, channels_2)
        feat = self.cell_encoder.out_features  # 80*4*4 = 1280
        self.head = nn.Sequential(
            nn.Linear(feat, 256),
            nn.ELU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def _split_grid_to_cells(self, x: torch.Tensor) -> torch.Tensor:
        b, ps = x.shape[0], self.puzzle_size
        return x.view(b, ps, 28, ps, 28).permute(0, 1, 3, 2, 4).contiguous().view(b, ps * ps, 28, 28)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        cells = self._split_grid_to_cells(x)  # (B, 16, 28, 28)
        n = cells.shape[1]
        flat = cells.reshape(b * n, 1, 28, 28)
        features = self.cell_encoder(flat).reshape(b, n, -1).mean(dim=1)
        return self.head(features)


# ---------------------------------------------------------------------------
# Experiment 2: Shared full-grid backbone (two variants)
# ---------------------------------------------------------------------------

class FullGridBackboneA(nn.Module):
    """Experiment 2a backbone: standard CNN with AdaptiveAvgPool → ps×ps feature map.

    Input:  (batch, 28*ps, 28*ps) full puzzle grid (112×112 for ps=4, 252×252 for ps=9)
    Output: (batch, out_channels, ps, ps) — one spatial position per cell
    """

    def __init__(self, out_channels: int = 256, puzzle_size: int = 4):
        super().__init__()
        self.out_channels = out_channels
        self.puzzle_size = puzzle_size
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ELU(), nn.MaxPool2d(2),
            nn.Conv2d(128, out_channels, 3, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d((puzzle_size, puzzle_size)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.features(x)


class FullGridBackboneB(nn.Module):
    """Experiment 2b backbone: patch-embedding stride-28 conv → 4×4 feature map.

    Input:  (batch, 112, 112) full puzzle grid
    Output: (batch, out_channels, 4, 4) — exact cell-boundary spatial alignment

    The first conv uses kernel=28, stride=28 (one patch per cell), giving hard
    spatial alignment between feature positions and puzzle cells. Subsequent
    convolutions refine features on the 4×4 map without changing spatial size.
    """

    def __init__(self, out_channels: int = 256, patch_channels: int = 64):
        super().__init__()
        self.out_channels = out_channels
        self.patch_embed = nn.Conv2d(1, patch_channels, kernel_size=28, stride=28)  # 112→4
        self.features = nn.Sequential(
            nn.GroupNorm(8, patch_channels), nn.ELU(),
            nn.Conv2d(patch_channels, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.ELU(),  # 4→4
            nn.Conv2d(128, out_channels, 3, padding=1), nn.GroupNorm(8, out_channels), nn.ELU(),  # 4→4
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.features(self.patch_embed(x))


class FullGridSharedModule(nn.Module):
    """Shared-backbone Grounder module for Experiment 2.

    All predicates receive the full 112×112 puzzle grid. The backbone produces
    a (B, C, 4, 4) spatial feature map; each (row, col) position maps to one cell.
    Each predicate has its own lightweight head reading from this feature map.

    Group and puzzle heads are added lazily (add_group_heads / add_puzzle_head)
    to maintain the same stage-introduction discipline as independent networks.
    """

    def __init__(self, backbone: nn.Module, num_digits: int, puzzle_size: int):
        super().__init__()
        self.backbone = backbone
        self.num_digits = num_digits
        self.puzzle_size = puzzle_size
        C = backbone.out_channels

        self.digit_head = nn.Sequential(
            nn.Linear(C, 64),
            nn.ELU(),
            nn.Linear(64, num_digits),
        )

        self.group_heads: Optional[nn.ModuleDict] = None
        self.puzzle_head: Optional[nn.Module] = None
        self.puzzle_pos_embed: Optional[nn.Parameter] = None

        self._build_group_indices(puzzle_size)

    def _build_group_indices(self, ps: int) -> None:
        bs = int(ps ** 0.5)
        self._row_indices = [[(k, c) for c in range(ps)] for k in range(ps)]
        self._col_indices = [[(r, k) for r in range(ps)] for k in range(ps)]
        box_list = []
        for b in range(ps):
            br = (b // bs) * bs
            bc = (b % bs) * bs
            box_list.append([(br + di, bc + dj) for di in range(bs) for dj in range(bs)])
        self._box_indices = box_list

    def add_group_heads(self, device: torch.device) -> None:
        C = self.backbone.out_channels
        self.group_heads = nn.ModuleDict({
            "row": nn.Sequential(nn.Linear(C, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()),
            "col": nn.Sequential(nn.Linear(C, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()),
            "box": nn.Sequential(nn.Linear(C, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid()),
        }).to(device)

    def add_puzzle_head(self, device: torch.device) -> None:
        C = self.backbone.out_channels
        ps2 = self.puzzle_size * self.puzzle_size
        self.puzzle_head = nn.Sequential(
            nn.Linear(C, 128), nn.ELU(), nn.Linear(128, 1), nn.Sigmoid(),
        ).to(device)
        self.puzzle_pos_embed = nn.Parameter(
            torch.zeros(ps2, C, device=device)
        )
        nn.init.normal_(self.puzzle_pos_embed, std=0.01)

    def _get_cell_features(self, features: torch.Tensor, r: int, c: int) -> torch.Tensor:
        return features[:, :, r, c]  # (B, C)

    def _group_mean_features(self, features: torch.Tensor, group_type: str, k: int) -> torch.Tensor:
        if group_type == "row":
            indices = self._row_indices[k]
        elif group_type == "col":
            indices = self._col_indices[k]
        else:
            indices = self._box_indices[k]
        stacked = torch.stack([self._get_cell_features(features, r, c) for r, c in indices], dim=1)
        return stacked.mean(dim=1)  # (B, C)

    def forward_backbone(self, grid: torch.Tensor) -> torch.Tensor:
        return self.backbone(grid)  # (B, C, 4, 4)

    def forward_digit_logits(self, grid: torch.Tensor) -> torch.Tensor:
        features = self.forward_backbone(grid)
        B, C, _, _ = features.shape
        ps = self.puzzle_size
        cell_features = features.permute(0, 2, 3, 1).reshape(B, ps * ps, C)
        return self.digit_head(cell_features)  # (B, ps*ps, num_digits)

    def forward_digit(self, grid: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_digit_logits(grid), dim=-1)

    def forward_group(self, grid: torch.Tensor, group_type: str, k: int) -> torch.Tensor:
        if self.group_heads is None:
            raise RuntimeError("Group heads not initialised — call add_group_heads first.")
        features = self.forward_backbone(grid)
        group_feat = self._group_mean_features(features, group_type, k)
        return self.group_heads[group_type](group_feat)  # (B, 1)

    def forward_all_groups(self, grid: torch.Tensor) -> Dict[str, torch.Tensor]:
        """All group probabilities in one backbone pass — keyed by 'row_k', 'col_k', 'box_k'."""
        if self.group_heads is None:
            raise RuntimeError("Group heads not initialised — call add_group_heads first.")
        features = self.forward_backbone(grid)
        ps = self.puzzle_size
        result: Dict[str, torch.Tensor] = {}
        for gtype, indices_list in [("row", self._row_indices), ("col", self._col_indices), ("box", self._box_indices)]:
            for k in range(ps):
                feat = self._group_mean_features(features, gtype, k)
                result[f"{gtype}_{k}"] = self.group_heads[gtype](feat)  # (B, 1)
        return result

    def forward_puzzle(self, grid: torch.Tensor) -> torch.Tensor:
        if self.puzzle_head is None:
            raise RuntimeError("Puzzle head not initialised — call add_puzzle_head first.")
        features = self.forward_backbone(grid)
        B, C, _, _ = features.shape
        ps = self.puzzle_size
        cell_features = features.permute(0, 2, 3, 1).reshape(B, ps * ps, C)
        cell_features = cell_features + self.puzzle_pos_embed.unsqueeze(0)
        pooled = cell_features.mean(dim=1)
        return self.puzzle_head(pooled)  # (B, 1)
