# Tiny NNUE Chess (Rust → WASM SIMD128)

Self-contained, zero-backend, browser-native chess engine powered by a quantized `768 -> 128x2 -> 1` SCReLU NNUE compiled to WebAssembly with `simd128`, running in a dedicated Web Worker.

## Directory Layout
```text
.
├── engine/                 # Rust crate (no_std-friendly core)
│   ├── Cargo.toml
│   ├── .cargo/config.toml  # Enables wasm32 target-feature=+simd128
│   ├── assets/nnue.bin     # Optional embedded TNUE v1 weights (feature: embedded-nnue)
│   └── src/
│       ├── bitboard.rs     # 64-bit bitboards, Hyperbola Quintessence & rank LUT
│       ├── position.rs     # Board state, Zobrist hashing, make/unmake, FEN parser
│       ├── movegen.rs      # Legal move generator (castling, EP, promotions) + perft
│       ├── nnue.rs         # 768->128x2->1 SCReLU quantized NNUE + WASM SIMD128
│       ├── eval.rs         # Tapered PeSTO PSQT fallback + NNUE switch
│       ├── search.rs       # Resumable ID PVS, TT, NMP, LMR, quiescence, heuristics
│       ├── wasm.rs         # wasm-bindgen Engine API
│       └── lib.rs
├── trainer/
│   ├── train_nnue.py       # PyTorch SCReLU trainer (FEN | cp | wdl)
│   ├── export_bin.py       # Quantizer to little-endian i16 TNUE v1 + PeSTO bootstrap
│   ├── colab_train.ipynb   # Ready-to-run Google Colab GPU training notebook
│   └── requirements.txt
├── .github/workflows/
│   └── train-nnue.yml      # GitHub Actions manual workflow to train & export nnue.bin
└── web/
    ├── index.html          # Single-file board UI, eval bar, telemetry, controls
    ├── worker.js           # Web Worker hosting WASM with chunked cooperative search
    └── pkg/                # Output of wasm-pack build
```

## Build & Test

### 1. Rust unit tests & perft
```bash
cd engine
cargo test --release
cargo clippy --all-targets --features embedded-nnue -- -D warnings
```

### 2. Generate bootstrap NNUE (no PyTorch required)
```bash
python trainer/export_bin.py --bootstrap-pesto --out engine/assets/nnue.bin
```

### 3. Build WASM SIMD128
Embedded NNUE mode:
```bash
wasm-pack build engine --target web --release --out-dir ../web/pkg -- --features embedded-nnue
```
PSQT-only fallback mode:
```bash
wasm-pack build engine --target web --release --out-dir ../web/pkg-psqt -- --no-default-features --features std
```

### 4. Serve locally
```bash
cd web
python -m http.server 8080
```
Open `http://localhost:8080`. No COOP/COEP headers or `SharedArrayBuffer` required—mid-search `stop` stays responsive via node-budgeted cooperative chunks (`search_step`).

## Training a Strong Net (Colab / GitHub Actions)
- **Google Colab:** Open `trainer/colab_train.ipynb`, point `--data` at a `FEN | cp | wdl` corpus (tens to hundreds of millions of scored positions are needed for ~2600–3000+ Elo), run training, download `nnue.bin`, and either place it at `engine/assets/nnue.bin` and rebuild or hot-load it directly via **Load nnue.bin** in the UI.
- **GitHub Actions:** Trigger the **Train & Verify Tiny NNUE** workflow in the Actions tab with `mode=smoke-test` or a `dataset_url` to produce a downloadable `nnue.bin` artifact.

## `TNUE` v1 Binary Format (little-endian)
- Header (16 bytes): `magic = b"TNUE"`, `version = u16(1)`, `input = u16(768)`, `hidden = u16(128)`, `qa = u16(255)`, `qb = u16(64)`, `scale = u16(400)`.
- Body: `ft_weights: [i16; 768 * 128]`, `ft_biases: [i16; 128]`, `out_weights: [i16; 256]`, `out_bias: i32` (`round(b_out * qa * qb)`).
- Total raw size: `197,396` bytes.
