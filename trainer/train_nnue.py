"""Train a 768 -> 128x2 -> 1 SCReLU NNUE on FEN/eval/WDL datasets.

Input format (default): one position per line as `FEN | cp | wdl`
where `cp` is White-perspective centipawns and `wdl` is in [0.0, 1.0]
(1.0 = White win, 0.5 = draw, 0.0 = Black win).
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

INPUT_SIZE = 768
HIDDEN_SIZE = 128
QA = 255
QB = 64
SCALE = 400.0
WDL_SCALE = 400.0

PIECE_MAP = {
    "P": (0, 0),
    "N": (0, 1),
    "B": (0, 2),
    "R": (0, 3),
    "Q": (0, 4),
    "K": (0, 5),
    "p": (1, 0),
    "n": (1, 1),
    "b": (1, 2),
    "r": (1, 3),
    "q": (1, 4),
    "k": (1, 5),
}


def fen_to_features(fen: str) -> tuple[list[int], list[int], int]:
    """Return (white_feats, black_feats, side_to_move) matching engine/src/position.rs."""
    parts = fen.split()
    placement = parts[0]
    side = 0 if (len(parts) < 2 or parts[1] == "w") else 1

    white_feats: list[int] = []
    black_feats: list[int] = []
    rank = 7
    file = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        elif ch in PIECE_MAP:
            color, ptype = PIECE_MAP[ch]
            sq = rank * 8 + file
            # White perspective: color_rel = color, sq_rel = sq
            white_feats.append(color * 384 + ptype * 64 + sq)
            # Black perspective: color_rel = 1 - color, sq_rel = sq ^ 56
            black_feats.append((1 - color) * 384 + ptype * 64 + (sq ^ 56))
            file += 1
    return white_feats, black_feats, side


class PositionDataset(Dataset):
    def __init__(self, samples: list[tuple[str, float, float]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], int, float, float]:
        fen, cp, wdl = self.samples[idx]
        wf, bf, side = fen_to_features(fen)
        return wf, bf, side, cp, wdl


def collate_sparse(batch):
    stm_idx: list[int] = []
    stm_off = [0]
    ntm_idx: list[int] = []
    ntm_off = [0]
    cps: list[float] = []
    wdls: list[float] = []
    sides: list[float] = []

    for wf, bf, side, cp, wdl in batch:
        if side == 0:
            stm_idx.extend(wf)
            ntm_idx.extend(bf)
            sides.append(1.0)
        else:
            stm_idx.extend(bf)
            ntm_idx.extend(wf)
            sides.append(-1.0)
        stm_off.append(len(stm_idx))
        ntm_off.append(len(ntm_idx))
        cps.append(cp)
        wdls.append(wdl)

    return (
        torch.tensor(stm_idx, dtype=torch.long),
        torch.tensor(stm_off[:-1], dtype=torch.long),
        torch.tensor(ntm_idx, dtype=torch.long),
        torch.tensor(ntm_off[:-1], dtype=torch.long),
        torch.tensor(sides, dtype=torch.float32),
        torch.tensor(cps, dtype=torch.float32),
        torch.tensor(wdls, dtype=torch.float32),
    )


class TinyNnue(nn.Module):
    def __init__(self, input_size: int = INPUT_SIZE, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.ft = nn.EmbeddingBag(input_size, hidden_size, mode="sum", sparse=False)
        self.ft_bias = nn.Parameter(torch.zeros(hidden_size))
        self.out = nn.Linear(hidden_size * 2, 1, bias=True)

        nn.init.normal_(self.ft.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        stm_idx: torch.Tensor,
        stm_off: torch.Tensor,
        ntm_idx: torch.Tensor,
        ntm_off: torch.Tensor,
    ) -> torch.Tensor:
        stm_acc = self.ft(stm_idx, stm_off) + self.ft_bias
        ntm_acc = self.ft(ntm_idx, ntm_off) + self.ft_bias
        hidden = torch.cat([stm_acc, ntm_acc], dim=1)
        screlu = torch.clamp(hidden, 0.0, 1.0).pow(2)
        return self.out(screlu).squeeze(-1) * SCALE

    @torch.no_grad()
    def clamp_weights(self) -> None:
        # Keeps quantized i16 accumulators and products well within safe bounds.
        self.ft.weight.clamp_(-1.98, 1.98)
        self.ft_bias.clamp_(-1.98, 1.98)
        self.out.weight.clamp_(-1.98, 1.98)


def load_text_dataset(path: Path, max_rows: int) -> list[tuple[str, float, float]]:
    rows: list[tuple[str, float, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                continue
            fen = parts[0]
            cp = float(parts[1])
            wdl = float(parts[2]) if len(parts) >= 3 else 1.0 / (1.0 + math.exp(-cp / WDL_SCALE))
            rows.append((fen, cp, wdl))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def generate_smoke_samples(count: int, seed: int) -> list[tuple[str, float, float]]:
    import chess  # type: ignore

    material = {
        chess.PAWN: 100.0,
        chess.KNIGHT: 320.0,
        chess.BISHOP: 330.0,
        chess.ROOK: 500.0,
        chess.QUEEN: 900.0,
        chess.KING: 0.0,
    }
    rng = random.Random(seed)
    rows: list[tuple[str, float, float]] = []
    board = chess.Board()
    for _ in range(count):
        if board.is_game_over() or board.fullmove_number > 60:
            board.reset()
        moves = list(board.legal_moves)
        if not moves:
            board.reset()
            continue
        board.push(rng.choice(moves))
        score = 0.0
        for sq, piece in board.piece_map().items():
            sign = 1.0 if piece.color == chess.WHITE else -1.0
            rank = chess.square_rank(sq)
            file = chess.square_file(sq)
            center = (3.5 - abs(3.5 - file)) + (3.5 - abs(3.5 - rank))
            score += sign * (material[piece.piece_type] + center * 4.0)
        wdl = 1.0 / (1.0 + math.exp(-score / WDL_SCALE))
        rows.append((board.fen(), score, wdl))
    return rows


def evaluate_epoch(model: TinyNnue, loader: DataLoader, device: torch.device, wdl_lambda: float) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for stm_idx, stm_off, ntm_idx, ntm_off, sides, cps, wdls in loader:
            stm_idx = stm_idx.to(device)
            stm_off = stm_off.to(device)
            ntm_idx = ntm_idx.to(device)
            ntm_off = ntm_off.to(device)
            sides = sides.to(device)
            cps = cps.to(device)
            wdls = wdls.to(device)

            pred_stm = model(stm_idx, stm_off, ntm_idx, ntm_off)
            pred_w = pred_stm * sides
            pred_sig = torch.sigmoid(pred_w / WDL_SCALE)
            target_cp = torch.sigmoid(cps / WDL_SCALE)
            target = wdl_lambda * target_cp + (1.0 - wdl_lambda) * wdls
            loss = torch.mean((pred_sig - target) ** 2)
            n = cps.shape[0]
            total_loss += float(loss.item()) * n
            total_n += n
    return total_loss / max(1, total_n)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 768->128x2->1 SCReLU NNUE")
    p.add_argument("--data", type=Path, help="Path to `FEN | cp | wdl` text file")
    p.add_argument("--out", type=Path, default=Path("nnue.pt"), help="Output PyTorch checkpoint")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wdl-lambda", type=float, default=0.75, help="Blend weight on cp sigmoid vs game WDL")
    p.add_argument("--max-rows", type=int, default=0, help="Limit dataset rows (0 = all)")
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Train briefly on synthetic positions")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.smoke_test:
        rows = generate_smoke_samples(4096, args.seed)
    elif args.data is not None:
        rows = load_text_dataset(args.data, args.max_rows)
    else:
        raise SystemExit("Provide --data <path> or --smoke-test")

    if len(rows) < 64:
        raise SystemExit(f"Need at least 64 samples, got {len(rows)}")

    random.shuffle(rows)
    val_count = max(16, int(len(rows) * args.val_fraction))
    val_rows = rows[:val_count]
    train_rows = rows[val_count:]

    train_loader = DataLoader(
        PositionDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_sparse,
    )
    val_loader = DataLoader(
        PositionDataset(val_rows),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_sparse,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyNnue().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_state = None

    print(f"Training on {len(train_rows)} positions (val {len(val_rows)}) using {device}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for stm_idx, stm_off, ntm_idx, ntm_off, sides, cps, wdls in train_loader:
            stm_idx = stm_idx.to(device)
            stm_off = stm_off.to(device)
            ntm_idx = ntm_idx.to(device)
            ntm_off = ntm_off.to(device)
            sides = sides.to(device)
            cps = cps.to(device)
            wdls = wdls.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred_stm = model(stm_idx, stm_off, ntm_idx, ntm_off)
            pred_w = pred_stm * sides
            pred_sig = torch.sigmoid(pred_w / WDL_SCALE)
            target_cp = torch.sigmoid(cps / WDL_SCALE)
            target = args.wdl_lambda * target_cp + (1.0 - args.wdl_lambda) * wdls
            loss = torch.mean((pred_sig - target) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.clamp_weights()

            n = cps.shape[0]
            total_loss += float(loss.item()) * n
            total_n += n

        scheduler.step()
        train_loss = total_loss / max(1, total_n)
        val_loss = evaluate_epoch(model, val_loader, device, args.wdl_lambda)
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(f"epoch {epoch:3d}/{args.epochs}  train={train_loss:.6f}  val={val_loss:.6f}{marker}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state if best_state is not None else model.state_dict(),
            "input_size": INPUT_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "qa": QA,
            "qb": QB,
            "scale": int(SCALE),
        },
        args.out,
    )
    print(f"Saved best checkpoint (val={best_val:.6f}) to {args.out}")


if __name__ == "__main__":
    main()
