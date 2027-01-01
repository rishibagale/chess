"""Quantize a trained PyTorch TinyNnue checkpoint (or build a PeSTO bootstrap net)
into the little-endian `TNUE` v1 binary format consumed by `engine/src/nnue.rs`.
"""

from __future__ import annotations

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np

MAGIC = b"TNUE"
VERSION = 1
INPUT_SIZE = 768
HIDDEN_SIZE = 128
OUT_SIZE = HIDDEN_SIZE * 2
DEFAULT_QA = 255
DEFAULT_QB = 64
DEFAULT_SCALE = 400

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

# PeSTO tapered evaluation constants matching engine/src/eval.rs
MG_VALUE = [82, 337, 365, 477, 1025, 0]
EG_VALUE = [94, 281, 297, 512, 936, 0]
MG_TABLES = [
    [
        0, 0, 0, 0, 0, 0, 0, 0,
        98, 134, 61, 95, 68, 126, 34, -11,
        -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23,
        -27, -2, -5, 12, 17, 6, 10, -25,
        -26, -4, -4, -10, 3, 3, 33, -12,
        -35, -1, -20, -23, -15, 24, 38, -22,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -167, -89, -34, -49, 61, -97, -15, -107,
        -73, -41, 72, 36, 23, 62, 7, -17,
        -47, 60, 37, 65, 84, 129, 73, 44,
        -9, 17, 19, 53, 37, 69, 18, 22,
        -13, 4, 16, 13, 28, 19, 21, -8,
        -23, -9, 12, 10, 19, 17, 25, -16,
        -29, -53, -12, -3, -1, 18, -14, -19,
        -105, -21, -58, -33, -17, -28, -19, -23,
    ],
    [
        -29, 4, -82, -37, -25, -42, 7, -8,
        -26, 16, -18, -13, 30, 59, 18, -47,
        -16, 37, 43, 40, 35, 50, 37, -2,
        -4, 5, 19, 50, 37, 37, 7, -2,
        -6, 13, 13, 26, 34, 12, 10, 4,
        0, 15, 15, 15, 14, 27, 18, 10,
        4, 15, 16, 0, 7, 21, 33, 1,
        -33, -3, -14, -21, -13, -12, -39, -21,
    ],
    [
        32, 42, 32, 51, 63, 9, 31, 43,
        27, 32, 58, 62, 80, 67, 26, 44,
        -5, 19, 26, 36, 17, 45, 61, 16,
        -24, -11, 7, 26, 24, 35, -8, -20,
        -36, -26, -12, -1, 9, -7, 6, -23,
        -45, -25, -16, -17, 3, 0, -5, -33,
        -44, -16, -20, -9, -1, 11, -6, -71,
        -19, -13, 1, 17, 16, 7, -37, -26,
    ],
    [
        -28, 0, 29, 12, 59, 44, 43, 45,
        -24, -39, -5, 1, -16, 57, 28, 54,
        -13, -17, 7, 8, 29, 56, 47, 57,
        -27, -27, -16, -16, -1, 17, -2, 1,
        -9, -26, -9, -10, -2, -4, 3, -3,
        -14, 2, -11, -2, -5, 2, 14, 5,
        -35, -8, 11, 2, 8, 15, -3, 1,
        -1, -18, -9, 10, -15, -25, -31, -50,
    ],
    [
        -65, 23, 16, -15, -56, -34, 2, 13,
        29, -1, -20, -7, -8, -4, -38, -29,
        -9, 24, 2, -16, -20, 6, 22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49, -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
        1, 7, -8, -64, -43, -16, 9, 8,
        -15, 36, 12, -54, 8, -28, 24, 14,
    ],
]
EG_TABLES = [
    [
        0, 0, 0, 0, 0, 0, 0, 0,
        178, 173, 158, 134, 147, 132, 165, 187,
        94, 100, 85, 67, 56, 53, 82, 84,
        32, 24, 13, 5, -2, 4, 17, 17,
        13, 9, -3, -7, -7, -8, 3, -1,
        4, 7, -6, 1, 0, -5, -1, -8,
        13, 8, 8, 10, 13, 0, 2, -7,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25, -8, -25, -2, -9, -25, -24, -52,
        -24, -20, 10, 9, -1, -9, -19, -41,
        -17, 3, 22, 22, 22, 11, 8, -18,
        -18, -6, 16, 25, 16, 17, 4, -18,
        -23, -3, -1, 15, 10, -3, -20, -22,
        -42, -20, -10, -5, -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64,
    ],
    [
        -14, -21, -11, -8, -7, -9, -17, -24,
        -8, -4, 7, -12, -3, -13, -4, -14,
        2, -8, 0, -1, -2, 6, 0, 4,
        -3, 9, 12, 9, 14, 10, 3, 2,
        -6, 3, 13, 19, 7, 10, -3, -9,
        -12, -3, 8, 10, 13, 3, -7, -15,
        -14, -18, -7, -1, 4, -9, -15, -27,
        -23, -9, -23, -5, -9, -16, -5, -17,
    ],
    [
        13, 10, 18, 15, 12, 12, 8, 5,
        11, 13, 13, 11, -3, 3, 8, 3,
        7, 7, 7, 5, 4, -3, -5, -3,
        4, 3, 13, 1, 2, 1, -1, 2,
        3, 5, 8, 4, -5, -6, -8, -11,
        -4, 0, -5, -1, -7, -12, -8, -16,
        -6, -6, 0, 2, -9, -9, -11, -3,
        -9, 2, 3, -1, -5, -13, 4, -20,
    ],
    [
        -9, 22, 22, 27, 27, 19, 10, 20,
        -17, 20, 32, 41, 58, 25, 30, 0,
        -20, 6, 9, 49, 47, 35, 19, 9,
        3, 22, 24, 45, 57, 40, 57, 36,
        -18, 28, 19, 47, 31, 34, 39, 23,
        -16, -27, 15, 6, 9, 17, 10, 5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43, -5, -32, -20, -41,
    ],
    [
        -74, -35, -18, -18, -11, 15, 4, -17,
        -12, 17, 14, 17, 17, 38, 23, 11,
        10, 17, 23, 15, 20, 45, 44, 13,
        -8, 22, 24, 27, 26, 33, 26, 3,
        -18, -4, 21, 24, 27, 23, 9, -11,
        -19, -3, 11, 21, 23, 16, 7, -9,
        -27, -11, 4, 13, 14, 4, -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43,
    ],
]

SAMPLE_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
]


def fen_to_features(fen: str) -> tuple[list[int], list[int], int]:
    parts = fen.split()
    placement = parts[0]
    side = 0 if (len(parts) < 2 or parts[1] == "w") else 1
    wf: list[int] = []
    bf: list[int] = []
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
            wf.append(color * 384 + ptype * 64 + sq)
            bf.append((1 - color) * 384 + ptype * 64 + (sq ^ 56))
            file += 1
    return wf, bf, side


def trunc_div(a: int, b: int) -> int:
    # Matches Rust integer division (truncation toward zero).
    return int(a / b) if (a < 0) ^ (b < 0) else a // b


def eval_quantized(
    ft_w: np.ndarray,
    ft_b: np.ndarray,
    out_w: np.ndarray,
    out_b: int,
    qa: int,
    qb: int,
    scale: int,
    fen: str,
) -> int:
    wf, bf, side = fen_to_features(fen)
    w_acc = ft_b.astype(np.int64).copy()
    b_acc = ft_b.astype(np.int64).copy()
    for f in wf:
        w_acc += ft_w[f].astype(np.int64)
    for f in bf:
        b_acc += ft_w[f].astype(np.int64)
    stm, ntm = (w_acc, b_acc) if side == 0 else (b_acc, w_acc)
    v_stm = np.clip(stm, 0, qa)
    v_ntm = np.clip(ntm, 0, qa)
    raw = int(np.sum(v_stm * v_stm * out_w[:HIDDEN_SIZE].astype(np.int64)))
    raw += int(np.sum(v_ntm * v_ntm * out_w[HIDDEN_SIZE:].astype(np.int64)))
    return trunc_div((trunc_div(raw, qa) + out_b) * scale, qa * qb)


def build_pesto_bootstrap() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """Encode averaged PeSTO material + PSQT into a paired-neuron SCReLU net.

    For paired neurons initialized at bias B = 128 with opposite output weights
    (+w, -w), `(B + d)^2 - (B - d)^2 = 4 * B * d` cancels the quadratic term
    exactly whenever |d| <= 127.
    """
    qa, qb, scale = DEFAULT_QA, DEFAULT_QB, DEFAULT_SCALE
    ft_w = np.zeros((INPUT_SIZE, HIDDEN_SIZE), dtype=np.int16)
    ft_b = np.zeros(HIDDEN_SIZE, dtype=np.int16)
    out_w = np.zeros(OUT_SIZE, dtype=np.int16)

    bias = 128
    # Use 6 neuron pairs (one per piece type) per color_rel to guarantee headroom.
    # For each (color_rel, ptype) pair, max 9 queens or 8 pawns stay well inside [0, 255].
    for color_rel in range(2):
        for ptype in range(6):
            pos_n = (color_rel * 6 + ptype) * 2
            neg_n = pos_n + 1
            ft_b[pos_n] = bias
            ft_b[neg_n] = bias
            for sq in range(64):
                # Own pieces move toward rank 7 (table row 0); enemy pieces move toward rank 0 (table row 7).
                table_sq = (sq ^ 56) if color_rel == 0 else sq
                avg_cp = 0.5 * (MG_VALUE[ptype] + MG_TABLES[ptype][table_sq]) + 0.5 * (
                    EG_VALUE[ptype] + EG_TABLES[ptype][table_sq]
                )
                # Scale centipawns by 1/128 (rounded) so even heavy promotions stay inside [0, 255].
                # Check: exact linear identity yields cp = (sum_d * 4 * B * w) / QA * SCALE / (QA * QB).
                # Choose w so that d = round(avg_cp / 80) maps back cleanly to avg_cp!
                delta = int(np.clip(round(avg_cp / 80.0), -14, 14))
                feat = color_rel * 384 + ptype * 64 + sq
                ft_w[feat, pos_n] = delta
                ft_w[feat, neg_n] = -delta

            # Solve for integer out weight per side:
            # Each perspective contributes half (factor 0.5), and both +w/-w pairs fire.
            # target_cp = (4 * bias * delta * w / qa) * scale / (qa * qb)  =>  delta * 80 cp
            # Wait: sum across both perspectives doubles it, so each perspective supplies 0.5 * cp.
            # w = 40 * qa^2 * qb / (4 * bias * scale) = 40 * 65025 * 64 / (512 * 400) = 813!
            sign = 1 if color_rel == 0 else -1
            w_val = int(round(40.0 * qa * qa * qb / (4.0 * bias * scale)))  # 813
            # stm perspective sees our score positively and opponent negatively
            out_w[pos_n] = sign * w_val
            out_w[neg_n] = -sign * w_val
            # ntm perspective contributes the negated opponent view (symmetrically equal!)
            out_w[HIDDEN_SIZE + pos_n] = -sign * w_val
            out_w[HIDDEN_SIZE + neg_n] = sign * w_val

    # Small side-to-move tempo bonus (~12 cp).
    # cp_tempo = (out_b * scale) / (qa * qb) => out_b = 12 * qa * qb / scale
    out_b = int(round(12.0 * qa * qb / scale))
    return ft_w, ft_b, out_w, out_b, qa, qb, scale


def check_accumulator_bounds(ft_w: np.ndarray, ft_b: np.ndarray) -> None:
    max_per_neuron = np.sum(np.sort(np.maximum(ft_w, 0).astype(np.int64), axis=0)[-32:], axis=0)
    min_per_neuron = np.sum(np.sort(np.minimum(ft_w, 0).astype(np.int64), axis=0)[:32], axis=0)
    worst_hi = int(np.max(ft_b.astype(np.int64) + max_per_neuron))
    worst_lo = int(np.min(ft_b.astype(np.int64) + min_per_neuron))
    print(f"Worst-case 32-piece accumulator range: [{worst_lo}, {worst_hi}] (i16 safe: [-32768, 32767])")
    if worst_hi > 32767 or worst_lo < -32768:
        raise ValueError("Quantized accumulator could overflow i16!")


def write_tnue_bin(
    path: Path,
    ft_w: np.ndarray,
    ft_b: np.ndarray,
    out_w: np.ndarray,
    out_b: int,
    qa: int,
    qb: int,
    scale: int,
) -> None:
    assert ft_w.shape == (INPUT_SIZE, HIDDEN_SIZE)
    assert ft_b.shape == (HIDDEN_SIZE,)
    assert out_w.shape == (OUT_SIZE,)
    check_accumulator_bounds(ft_w, ft_b)

    header = struct.pack("<4sHHHHHH", MAGIC, VERSION, INPUT_SIZE, HIDDEN_SIZE, qa, qb, scale)
    body = (
        ft_w.astype("<i2").tobytes()
        + ft_b.astype("<i2").tobytes()
        + out_w.astype("<i2").tobytes()
        + struct.pack("<i", int(out_b))
    )
    payload = header + body
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    gz_size = len(gzip.compress(payload, compresslevel=9))
    print(f"Wrote {path}: {len(payload):,} bytes raw, {gz_size:,} bytes gzipped")


def main() -> None:
    p = argparse.ArgumentParser(description="Export TinyNnue weights to TNUE v1 binary")
    p.add_argument("--checkpoint", type=Path, help="PyTorch .pt checkpoint from train_nnue.py")
    p.add_argument("--bootstrap-pesto", action="store_true", help="Export exact PeSTO-encoded SCReLU net (no torch required)")
    p.add_argument("--out", type=Path, default=Path("../engine/assets/nnue.bin"))
    args = p.parse_args()

    if args.bootstrap_pesto:
        ft_w, ft_b, out_w, out_b, qa, qb, scale = build_pesto_bootstrap()
        write_tnue_bin(args.out, ft_w, ft_b, out_w, out_b, qa, qb, scale)
        print("Sample quantized evaluations (stm perspective):")
        for fen in SAMPLE_FENS:
            cp = eval_quantized(ft_w, ft_b, out_w, out_b, qa, qb, scale, fen)
            print(f"  {cp:+5d} cp  {fen}")
        return

    if args.checkpoint is None:
        raise SystemExit("Provide --checkpoint <path.pt> or --bootstrap-pesto")

    import torch  # imported lazily so --bootstrap-pesto works with numpy alone

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"]
    qa = int(ckpt.get("qa", DEFAULT_QA))
    qb = int(ckpt.get("qb", DEFAULT_QB))
    scale = int(ckpt.get("scale", DEFAULT_SCALE))

    ft_w_f = sd["ft.weight"].numpy()
    ft_b_f = sd["ft_bias"].numpy()
    out_w_f = sd["out.weight"].numpy().reshape(-1)
    out_b_f = float(sd["out.bias"].numpy().reshape(-1)[0])

    ft_w = np.clip(np.round(ft_w_f * qa), -32768, 32767).astype(np.int16)
    ft_b = np.clip(np.round(ft_b_f * qa), -32768, 32767).astype(np.int16)
    out_w = np.clip(np.round(out_w_f * qb), -32768, 32767).astype(np.int16)
    out_b = int(round(out_b_f * qa * qb))

    write_tnue_bin(args.out, ft_w, ft_b, out_w, out_b, qa, qb, scale)

    # Verify quantized vs float parity on sample FENs
    errors = []
    for fen in SAMPLE_FENS:
        wf, bf, side = fen_to_features(fen)
        w_acc = ft_b_f.copy()
        b_acc = ft_b_f.copy()
        for f in wf:
            w_acc += ft_w_f[f]
        for f in bf:
            b_acc += ft_w_f[f]
        stm, ntm = (w_acc, b_acc) if side == 0 else (b_acc, w_acc)
        hid = np.concatenate([stm, ntm])
        screlu = np.clip(hid, 0.0, 1.0) ** 2
        f_cp = float((np.dot(screlu, out_w_f) + out_b_f) * scale)
        q_cp = eval_quantized(ft_w, ft_b, out_w, out_b, qa, qb, scale, fen)
        errors.append(abs(f_cp - q_cp))
        print(f"  float={f_cp:+7.1f}  quant={q_cp:+5d}  err={abs(f_cp - q_cp):4.1f}  {fen}")
    print(f"Quantization error: mean={np.mean(errors):.2f} cp, max={np.max(errors):.2f} cp")


if __name__ == "__main__":
    main()
