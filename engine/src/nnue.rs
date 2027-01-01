//! Quantized 768 -> 128x2 -> 1 SCReLU NNUE with WASM SIMD128 acceleration.
//!
//! Binary format (`TNUE` v1, little-endian):
//! - header (16 bytes): magic `b"TNUE"`, version `u16(1)`, input `u16(768)`,
//!   hidden `u16(128)`, qa `u16(255)`, qb `u16(64)`, scale `u16(400)`.
//! - `ft_weights`: `[i16; 768 * 128]` row-major `[feature][hidden]`
//! - `ft_biases`: `[i16; 128]`
//! - `out_weights`: `[i16; 256]` (`[0..128]` side-to-move, `[128..256]` opponent)
//! - `out_bias`: `i32` quantized as `round(b_out * qa * qb)`

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::position::{Color, Piece, Position, MAX_PLY};

pub const NNUE_MAGIC: [u8; 4] = *b"TNUE";
pub const NNUE_VERSION: u16 = 1;
pub const INPUT_SIZE: usize = 768;
pub const HIDDEN_SIZE: usize = 128;
pub const OUT_SIZE: usize = HIDDEN_SIZE * 2;
pub const HEADER_BYTES: usize = 16;
pub const EXPECTED_BYTES: usize =
    HEADER_BYTES + (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUT_SIZE) * 2 + 4;

#[cfg(feature = "embedded-nnue")]
pub const EMBEDDED_NNUE_BYTES: &[u8] = include_bytes!("../assets/nnue.bin");

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NnueError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u16),
    DimensionMismatch { input: u16, hidden: u16 },
    InvalidQuantParams,
    SizeMismatch { expected: usize, got: usize },
}

impl fmt::Display for NnueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnueError::TooShort => write!(f, "NNUE binary shorter than 16-byte header"),
            NnueError::BadMagic => write!(f, "invalid NNUE magic (expected TNUE)"),
            NnueError::UnsupportedVersion(v) => write!(f, "unsupported NNUE version {v}"),
            NnueError::DimensionMismatch { input, hidden } => {
                write!(f, "expected 768->128x2->1 net, got {input}->{hidden}x2->1")
            }
            NnueError::InvalidQuantParams => write!(f, "quantization parameters must be non-zero"),
            NnueError::SizeMismatch { expected, got } => {
                write!(f, "expected {expected} bytes for NNUE net, got {got}")
            }
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Debug)]
pub struct AlignedHidden(pub [i16; HIDDEN_SIZE]);

impl Default for AlignedHidden {
    fn default() -> Self {
        Self([0i16; HIDDEN_SIZE])
    }
}

#[derive(Clone, Debug)]
pub struct NnueNetwork {
    pub ft_weights: Box<[i16]>,
    pub ft_biases: AlignedHidden,
    pub out_weights_stm: AlignedHidden,
    pub out_weights_ntm: AlignedHidden,
    pub out_bias: i32,
    pub qa: i32,
    pub qb: i32,
    pub scale: i32,
}

#[inline(always)]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn read_i16_le(bytes: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn read_i32_le(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

impl NnueNetwork {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NnueError> {
        if bytes.len() < HEADER_BYTES {
            return Err(NnueError::TooShort);
        }
        if bytes[0..4] != NNUE_MAGIC {
            return Err(NnueError::BadMagic);
        }
        let version = read_u16_le(bytes, 4);
        if version != NNUE_VERSION {
            return Err(NnueError::UnsupportedVersion(version));
        }
        let input = read_u16_le(bytes, 6);
        let hidden = read_u16_le(bytes, 8);
        if input as usize != INPUT_SIZE || hidden as usize != HIDDEN_SIZE {
            return Err(NnueError::DimensionMismatch { input, hidden });
        }
        let qa = read_u16_le(bytes, 10) as i32;
        let qb = read_u16_le(bytes, 12) as i32;
        let scale = read_u16_le(bytes, 14) as i32;
        if qa <= 0 || qb <= 0 || scale <= 0 {
            return Err(NnueError::InvalidQuantParams);
        }
        if bytes.len() != EXPECTED_BYTES {
            return Err(NnueError::SizeMismatch {
                expected: EXPECTED_BYTES,
                got: bytes.len(),
            });
        }

        let mut off = HEADER_BYTES;
        let ft_len = INPUT_SIZE * HIDDEN_SIZE;
        let mut ft_weights = Vec::with_capacity(ft_len);
        for _ in 0..ft_len {
            ft_weights.push(read_i16_le(bytes, off));
            off += 2;
        }

        let mut ft_biases = AlignedHidden::default();
        for slot in &mut ft_biases.0 {
            *slot = read_i16_le(bytes, off);
            off += 2;
        }

        let mut out_weights_stm = AlignedHidden::default();
        for slot in &mut out_weights_stm.0 {
            *slot = read_i16_le(bytes, off);
            off += 2;
        }

        let mut out_weights_ntm = AlignedHidden::default();
        for slot in &mut out_weights_ntm.0 {
            *slot = read_i16_le(bytes, off);
            off += 2;
        }

        let out_bias = read_i32_le(bytes, off);

        Ok(Self {
            ft_weights: ft_weights.into_boxed_slice(),
            ft_biases,
            out_weights_stm,
            out_weights_ntm,
            out_bias,
            qa,
            qb,
            scale,
        })
    }

    #[inline(always)]
    pub fn feature_row(&self, feat_idx: usize) -> &[i16] {
        let start = feat_idx * HIDDEN_SIZE;
        &self.ft_weights[start..start + HIDDEN_SIZE]
    }
}

#[derive(Clone, Default)]
pub struct Accumulator {
    pub white: AlignedHidden,
    pub black: AlignedHidden,
}

impl Accumulator {
    #[inline(always)]
    pub fn reset_to_bias(&mut self, net: &NnueNetwork) {
        self.white.0 = net.ft_biases.0;
        self.black.0 = net.ft_biases.0;
    }

    #[inline(always)]
    pub fn add_piece(&mut self, net: &NnueNetwork, piece: Piece, sq: usize) {
        let wf = Position::nnue_feature_index(Color::White, piece, sq);
        let bf = Position::nnue_feature_index(Color::Black, piece, sq);
        add_slice(&mut self.white.0, net.feature_row(wf));
        add_slice(&mut self.black.0, net.feature_row(bf));
    }

    #[inline(always)]
    pub fn remove_piece(&mut self, net: &NnueNetwork, piece: Piece, sq: usize) {
        let wf = Position::nnue_feature_index(Color::White, piece, sq);
        let bf = Position::nnue_feature_index(Color::Black, piece, sq);
        sub_slice(&mut self.white.0, net.feature_row(wf));
        sub_slice(&mut self.black.0, net.feature_row(bf));
    }
}

#[derive(Clone)]
pub struct AccumulatorStack {
    stack: Vec<Accumulator>,
    top: usize,
}

impl Default for AccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

impl AccumulatorStack {
    pub fn new() -> Self {
        Self {
            stack: vec![Accumulator::default(); MAX_PLY + 16],
            top: 0,
        }
    }

    #[inline(always)]
    pub fn reset_to_bias(&mut self, net: &NnueNetwork) {
        self.top = 0;
        self.stack[0].reset_to_bias(net);
    }

    #[inline(always)]
    pub fn current(&self) -> &Accumulator {
        &self.stack[self.top]
    }

    #[inline(always)]
    pub fn current_mut(&mut self) -> &mut Accumulator {
        &mut self.stack[self.top]
    }

    #[inline(always)]
    pub fn push_copy(&mut self) {
        let next = self.top + 1;
        if next >= self.stack.len() {
            let copy = self.stack[self.top].clone();
            self.stack.push(copy);
        } else {
            // Split copy to satisfy borrow checker without extra allocation.
            let (left, right) = self.stack.split_at_mut(next);
            right[0].white.0 = left[self.top].white.0;
            right[0].black.0 = left[self.top].black.0;
        }
        self.top = next;
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        if self.top > 0 {
            self.top -= 1;
        }
    }
}

/// Evaluates the position from `side`'s perspective in centipawns.
pub fn evaluate(net: &NnueNetwork, acc: &Accumulator, side: Color) -> i32 {
    let (stm, ntm) = match side {
        Color::White => (&acc.white.0, &acc.black.0),
        Color::Black => (&acc.black.0, &acc.white.0),
    };
    let qa = net.qa as i16;
    let sum_stm = screlu_dot(stm, &net.out_weights_stm.0, qa);
    let sum_ntm = screlu_dot(ntm, &net.out_weights_ntm.0, qa);
    let raw = sum_stm + sum_ntm;
    let qa64 = net.qa as i64;
    let qb64 = net.qb as i64;
    let scale64 = net.scale as i64;
    let cp = ((raw / qa64) + net.out_bias as i64) * scale64 / (qa64 * qb64);
    cp as i32
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn add_slice(dst: &mut [i16; HIDDEN_SIZE], src: &[i16]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(s);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn sub_slice(dst: &mut [i16; HIDDEN_SIZE], src: &[i16]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_sub(s);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn screlu_dot(acc: &[i16; HIDDEN_SIZE], weights: &[i16; HIDDEN_SIZE], qa: i16) -> i64 {
    let mut sum = 0i64;
    for i in 0..HIDDEN_SIZE {
        let v = acc[i].clamp(0, qa) as i64;
        sum += v * v * weights[i] as i64;
    }
    sum
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn add_slice(dst: &mut [i16; HIDDEN_SIZE], src: &[i16]) {
    use core::arch::wasm32::{i16x8_add, v128, v128_load, v128_store};
    unsafe {
        let d_ptr = dst.as_mut_ptr() as *mut v128;
        let s_ptr = src.as_ptr() as *const v128;
        for i in 0..(HIDDEN_SIZE / 8) {
            let a = v128_load(d_ptr.add(i));
            let b = v128_load(s_ptr.add(i));
            v128_store(d_ptr.add(i), i16x8_add(a, b));
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sub_slice(dst: &mut [i16; HIDDEN_SIZE], src: &[i16]) {
    use core::arch::wasm32::{i16x8_sub, v128, v128_load, v128_store};
    unsafe {
        let d_ptr = dst.as_mut_ptr() as *mut v128;
        let s_ptr = src.as_ptr() as *const v128;
        for i in 0..(HIDDEN_SIZE / 8) {
            let a = v128_load(d_ptr.add(i));
            let b = v128_load(s_ptr.add(i));
            v128_store(d_ptr.add(i), i16x8_sub(a, b));
        }
    }
}

/// Widens `v^2 * w` to `i32` before summing into `i64` to avoid `i16` overflow when `|w| > 127`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn screlu_dot(acc: &[i16; HIDDEN_SIZE], weights: &[i16; HIDDEN_SIZE], qa: i16) -> i64 {
    use core::arch::wasm32::{
        i16x8_max, i16x8_min, i16x8_splat, i32x4_extend_high_i16x8, i32x4_extend_low_i16x8,
        i32x4_extmul_high_i16x8, i32x4_extmul_low_i16x8, i32x4_mul, i64x2_add,
        i64x2_extend_high_i32x4, i64x2_extend_low_i32x4, i64x2_extract_lane, i64x2_splat, v128,
        v128_load,
    };
    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(qa);
    let mut sum_lo = i64x2_splat(0);
    let mut sum_hi = i64x2_splat(0);
    unsafe {
        let a_ptr = acc.as_ptr() as *const v128;
        let w_ptr = weights.as_ptr() as *const v128;
        for i in 0..(HIDDEN_SIZE / 8) {
            let raw = v128_load(a_ptr.add(i));
            let v = i16x8_min(i16x8_max(raw, zero), max_v);
            let w = v128_load(w_ptr.add(i));

            let sq_lo = i32x4_extmul_low_i16x8(v, v);
            let sq_hi = i32x4_extmul_high_i16x8(v, v);
            let w_lo = i32x4_extend_low_i16x8(w);
            let w_hi = i32x4_extend_high_i16x8(w);

            let prod_lo = i32x4_mul(sq_lo, w_lo);
            let prod_hi = i32x4_mul(sq_hi, w_hi);

            sum_lo = i64x2_add(sum_lo, i64x2_extend_low_i32x4(prod_lo));
            sum_lo = i64x2_add(sum_lo, i64x2_extend_high_i32x4(prod_lo));
            sum_hi = i64x2_add(sum_hi, i64x2_extend_low_i32x4(prod_hi));
            sum_hi = i64x2_add(sum_hi, i64x2_extend_high_i32x4(prod_hi));
        }
    }
    let total = i64x2_add(sum_lo, sum_hi);
    i64x2_extract_lane::<0>(total) + i64x2_extract_lane::<1>(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{generate_legal, MoveList};

    fn make_synthetic_net_bytes() -> Vec<u8> {
        let mut buf = Vec::with_capacity(EXPECTED_BYTES);
        buf.extend_from_slice(&NNUE_MAGIC);
        buf.extend_from_slice(&NNUE_VERSION.to_le_bytes());
        buf.extend_from_slice(&(INPUT_SIZE as u16).to_le_bytes());
        buf.extend_from_slice(&(HIDDEN_SIZE as u16).to_le_bytes());
        buf.extend_from_slice(&255u16.to_le_bytes());
        buf.extend_from_slice(&64u16.to_le_bytes());
        buf.extend_from_slice(&400u16.to_le_bytes());

        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_i16 = |bound: i16| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state as i64).rem_euclid((bound as i64) * 2 + 1) - bound as i64) as i16
        };

        for _ in 0..(INPUT_SIZE * HIDDEN_SIZE) {
            buf.extend_from_slice(&next_i16(64).to_le_bytes());
        }
        for _ in 0..HIDDEN_SIZE {
            buf.extend_from_slice(&next_i16(32).to_le_bytes());
        }
        for _ in 0..OUT_SIZE {
            buf.extend_from_slice(&next_i16(200).to_le_bytes());
        }
        buf.extend_from_slice(&1234i32.to_le_bytes());
        buf
    }

    #[test]
    fn incremental_accumulator_matches_refresh() {
        let bytes = make_synthetic_net_bytes();
        let net = NnueNetwork::from_bytes(&bytes).unwrap();
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];

        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut acc_stack = AccumulatorStack::new();
            pos.refresh_accumulator(&net, &mut acc_stack);

            let mut list = MoveList::new();
            generate_legal(&mut pos, &mut list);
            for &mv in list.as_slice() {
                assert!(pos.make_move(mv, Some((&net, &mut acc_stack))));
                let inc_eval = evaluate(&net, acc_stack.current(), pos.side);
                let mut fresh_stack = AccumulatorStack::new();
                pos.refresh_accumulator(&net, &mut fresh_stack);
                let fresh_eval = evaluate(&net, fresh_stack.current(), pos.side);
                assert_eq!(inc_eval, fresh_eval, "mismatch on move {}", mv.to_uci());
                assert_eq!(acc_stack.current().white.0, fresh_stack.current().white.0);
                assert_eq!(acc_stack.current().black.0, fresh_stack.current().black.0);
                pos.unmake_move(Some(&mut acc_stack));
            }
        }
    }

    #[test]
    fn rejects_invalid_header() {
        let mut bytes = make_synthetic_net_bytes();
        bytes[0] = b'X';
        assert_eq!(NnueNetwork::from_bytes(&bytes).unwrap_err(), NnueError::BadMagic);
        assert_eq!(NnueNetwork::from_bytes(&[0u8; 4]).unwrap_err(), NnueError::TooShort);
    }
}
