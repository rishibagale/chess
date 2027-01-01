# Tiny NNUE Chess

**A zero-backend, browser-native chess engine powered by a quantized `768 → 128×2 → 1` SCReLU NNUE compiled from Rust to WebAssembly SIMD128 — running inside a Web Worker alongside synchronized 2D SVG and Three.js 3D Staunton boards.**

[![Live Demo](https://img.shields.io/badge/demo-vercel-d4a359?style=flat-square)](https://chess-lyart-nine.vercel.app/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b5563?style=flat-square)](./LICENSE)
[![Rust](https://img.shields.io/badge/engine-Rust%20%E2%86%92%20WASM%20SIMD128-9a5a3a?style=flat-square)](#architecture)

**Play live:** https://chess-lyart-nine.vercel.app/

![Tiny NNUE Chess — Synchronized 3D Three.js & 2D SVG Boards](docs/screenshots/both-view.png)

---

## What Is This?

Most browser chess apps either ship a multi-megabyte Stockfish build, stream moves over WebSockets from a backend server, or rely on slow JavaScript evaluators. **Tiny NNUE Chess** is built from scratch in Rust with a minimal quantized neural evaluation network (`768 → 128×2 → 1`, SCReLU), compiled directly to **WebAssembly with `simd128`**, and paired with a focused static web interface — no servers, no WebGPU, no bundler required.

Drop the `web/` folder onto any static host (Vercel, GitHub Pages, Cloudflare Pages) and the entire chess engine, neural evaluator, legality checker, and interactive 2D/3D boards run locally in the player's browser.

---

## What Makes It Unique

1. **48.2 KB gzipped engine + embedded NNUE today**
   The compiled WASM binary with embedded bootstrap NNUE weights is `121,422 B` raw (`49,341 B` gzipped — **48.2 KB**), and even a full dense trained network fits comfortably under the **400 KB gzipped** target (~140–225 KB total). Zero bulky magic attack tables sit in `.rodata` — sliding attacks use 6-op Hyperbola Quintessence plus a 512-byte rank lookup table.

2. **~1,000,000 NPS inside WebAssembly SIMD128**
   `engine/src/nnue.rs` uses native `wasm32` `simd128` intrinsics (`i16x8_add`/`sub` incremental accumulator updates and `i32x4_extmul_{low,high}_i16x8` + `i64x2_extend` SCReLU dot products) — avoiding the classic `i16` overflow trap when `|out_w| > 127` at `QA = 255` without sacrificing speed.

3. **Instant mid-search `Stop` without `SharedArrayBuffer`**
   Instead of blocking the Web Worker event loop or requiring COOP/COEP headers for `SharedArrayBuffer`, search runs on an explicit frame stack (`SearchSession::step(budget_nodes)`). The worker yields between node chunks via `setTimeout(0)`, preserving 100% of TT, killer, history, and PV progress while keeping `Stop` and position edits instantaneous on any static host.

4. **Bit-exact Python ↔ Rust ↔ WASM SIMD128 parity**
   The PyTorch quantizer (`trainer/export_bin.py`), native Rust scalar path, and browser WASM SIMD128 path agree to **0 centipawns** across every test position (matching truncation-toward-zero integer division and verified 32-piece `i16` accumulator bounds).

5. **Single source of truth with synchronized 2D & 3D boards**
   JavaScript never duplicates chess rules. Both the crisp **2D SVG board** and the procedural **Three.js 3D Staunton board** (`LatheGeometry` pieces, sculpted knight, canvas wood/brass PBR textures, soft shadows, parabolic move animations) query legal moves, game status, and evaluations directly from the Rust engine — switch seamlessly between **`3D`**, **`2D`**, and **`Both`** side by side.

---

## Measured Benchmarks & Payload

| Metric | Result |
|---|---|
| PSQT-only WASM (`web/pkg-psqt/`) | `113,365 B` raw · **`47,390 B` (46.3 KB) gzipped** |
| Embedded NNUE WASM (`web/pkg/`) | `121,422 B` raw · **`49,341 B` (48.2 KB) gzipped** |
| Kiwipete depth 7 (Node v22, WASM SIMD128 + NNUE) | `84,377` nodes · `84 ms` · **`1,006,724 NPS`** |
| Browser Web Worker search (Chrome, depth `10 / 18`) | **`590K – 1.01M NPS`** |
| Python ↔ Rust Scalar ↔ WASM SIMD128 eval error | **`0 cp`** across all verification FENs |
| Rust unit & `perft` suite (6 classic positions) | **8/8 passed** in `0.06s` (`clippy -D warnings` clean) |

> **Honest Strength Note:** The currently bundled `engine/assets/nnue.bin` is a **PeSTO-encoded bootstrap net** (constructed analytically using paired neurons `(B + d)² - (B - d)² = 4Bd`) so the full SCReLU SIMD128 pipeline runs cleanly out of the box. Reaching ~2600–3000+ Elo requires training the `768 → 128×2 → 1` network on tens to hundreds of millions of scored positions (e.g., Lichess eval database) using the included Colab notebook or GitHub Actions workflow.

---

## Architecture

```mermaid
flowchart LR
    UI["web/index.html<br/>Calm Atelier UI<br/>3D Three.js · 2D SVG · Both"] -->|postMessage| WK["web/worker.js<br/>Chunked Search Loop"]
    WK -->|"wasm-bindgen"| WASM["engine/src/wasm.rs<br/>Engine Instance"]
    WASM --> SEARCH["search.rs<br/>Frame-Stack ID PVS<br/>TT · NMP · LMR · QSearch"]
    SEARCH --> POS["position.rs + movegen.rs<br/>Bitboards · Zobrist · Undo"]
    SEARCH --> EVAL["eval.rs<br/>NNUE / Tapered PSQT"]
    EVAL --> NNUE["nnue.rs<br/>768→128×2→1 SCReLU<br/>WASM SIMD128 / Scalar"]
    TRAIN["trainer/<br/>train_nnue.py · export_bin.py<br/>Colab · GitHub Actions"] -.->|"nnue.bin (TNUE v1)"| NNUE
```

### Repository Structure
```text
.
├── engine/                     # Rust crate (no_std-friendly core)
│   ├── Cargo.toml
│   ├── .cargo/config.toml      # Enables wasm32 target-feature=+simd128
│   ├── assets/nnue.bin         # Embedded TNUE v1 weights (feature: embedded-nnue)
│   └── src/
│       ├── bitboard.rs         # 64-bit bitboards, Hyperbola Quintessence & rank LUT
│       ├── position.rs         # Board state, Zobrist hashing, make/unmake, FEN I/O
│       ├── movegen.rs          # Legal move generator (castling, EP, promotions) + perft
│       ├── nnue.rs             # 768->128x2->1 SCReLU NNUE + accumulator stack + SIMD128
│       ├── eval.rs             # Tapered PeSTO PSQT fallback + NNUE switch
│       ├── search.rs           # Resumable ID PVS, TT, NMP, LMR, quiescence, heuristics
│       ├── wasm.rs             # wasm-bindgen API (init, load_nnue, set_fen, search_step...)
│       └── lib.rs
├── trainer/                    # Offline Python/PyTorch training & quantization
│   ├── train_nnue.py           # Trains 768->128x2->1 SCReLU on `FEN | cp | wdl` data
│   ├── export_bin.py           # Quantizes .pt to TNUE v1 i16 (+ --bootstrap-pesto)
│   ├── colab_train.ipynb       # Ready-to-run Google Colab GPU training notebook
│   └── requirements.txt
├── .github/workflows/
│   └── train-nnue.yml          # Manual GitHub Actions workflow to train & export nnue.bin
├── web/                        # Static browser frontend (zero bundler)
│   ├── index.html              # Layout, 2D SVG board, promotion picker, analysis drawer
│   ├── board3d.js              # Three.js r186 procedural Staunton 3D board
│   ├── worker.js               # Dedicated Web Worker hosting WASM engine
│   └── pkg/                    # Compiled wasm-pack output (SIMD128 + wasm-opt -O3)
├── vercel.json                 # Static hosting config serving web/ with WASM headers
└── LICENSE                     # MIT License
```

---

## Quick Start

### Serve Locally
```bash
cd web
python -m http.server 8080
```
Open `http://localhost:8080`. Switch between **`3D`**, **`2D`**, and **`Both`** in the header, click **`Analysis`** to open the collapsible drawer (Depth/NPS/PV/Hash, FEN, `Load nnue.bin`), or play immediately.

### Run Tests & Clippy
```bash
cd engine
cargo test --release
cargo clippy --all-targets --features embedded-nnue -- -D warnings
```

### Rebuild WASM SIMD128
Embedded NNUE build (shipped in `web/pkg/`):
```bash
wasm-pack build engine --target web --release --out-dir ../web/pkg -- --features embedded-nnue
```
PSQT-only fallback build:
```bash
wasm-pack build engine --target web --release --out-dir ../web/pkg-psqt -- --no-default-features --features std
```

---

## Training a Stronger Net

### Option A: Google Colab (GPU)
Open [trainer/colab_train.ipynb](trainer/colab_train.ipynb), supply a `FEN | cp | wdl` dataset, train `TinyNnue`, export `nnue.bin`, and either:
- Hot-load `nnue.bin` straight into the running app via **Analysis → Load nnue.bin**, or
- Place it at `engine/assets/nnue.bin` and rebuild `web/pkg/`.

### Option B: GitHub Actions
Go to **Actions → Train & Verify Tiny NNUE → Run workflow**, choose `smoke-test` or supply a `dataset_url`, and download the `tiny-nnue-weights` (`nnue.bin`) artifact.

### `TNUE` v1 Binary Format (little-endian, `197,396` bytes)
| Offset | Field | Type | Value / Layout |
|---|---|---|---|
| `0..4` | `magic` | `[u8; 4]` | `b"TNUE"` |
| `4..6` | `version` | `u16` | `1` |
| `6..8` | `input_size` | `u16` | `768` (`color_rel * 384 + piece * 64 + sq_rel`) |
| `8..10` | `hidden_size` | `u16` | `128` |
| `10..12` | `qa` | `u16` | `255` |
| `12..14` | `qb` | `u16` | `64` |
| `14..16` | `scale` | `u16` | `400` |
| `16..196624` | `ft_weights` | `[i16; 768 × 128]` | Row-major `[feature][hidden]` |
| `196624..196880` | `ft_biases` | `[i16; 128]` | Feature transformer bias |
| `196880..197392` | `out_weights` | `[i16; 256]` | `[0..128]` side-to-move, `[128..256]` opponent |
| `197392..197396` | `out_bias` | `i32` | `round(b_out * qa * qb)` |

---

## Deployment

Configured for zero-build static deployment on Vercel via [vercel.json](vercel.json) (`framework: null`, `buildCommand: ""`, `outputDirectory: "web"`). Every push to `main` redeploys automatically with `Content-Type: application/wasm`.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2027 Rishi Bagale.
