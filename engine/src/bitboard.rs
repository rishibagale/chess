//! 64-bit bitboard primitives and attack generation.
//!
//! Sliding attacks use Hyperbola Quintessence for files, diagonals, and
//! anti-diagonals (zero table overhead, 1 bit per byte) plus a 512-byte
//! inner-occupancy lookup for ranks.

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;
pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;
pub const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);

pub const RANK_1: u64 = 0xFF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

#[inline(always)]
pub const fn sq_bb(sq: usize) -> u64 {
    1u64 << sq
}

#[inline(always)]
pub const fn file_of(sq: usize) -> usize {
    sq & 7
}

#[inline(always)]
pub const fn rank_of(sq: usize) -> usize {
    sq >> 3
}

#[inline(always)]
pub const fn flip_rank(sq: usize) -> usize {
    sq ^ 56
}

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

const fn compute_knight_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        let mut att = 0u64;
        att |= (b & NOT_FILE_H) << 17;
        att |= (b & NOT_FILE_A) << 15;
        att |= (b & NOT_FILE_GH) << 10;
        att |= (b & NOT_FILE_AB) << 6;
        att |= (b & NOT_FILE_H) >> 15;
        att |= (b & NOT_FILE_A) >> 17;
        att |= (b & NOT_FILE_GH) >> 6;
        att |= (b & NOT_FILE_AB) >> 10;
        table[sq] = att;
        sq += 1;
    }
    table
}

const fn compute_king_attacks() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        let horiz = ((b & NOT_FILE_H) << 1) | ((b & NOT_FILE_A) >> 1);
        let spread = b | horiz;
        table[sq] = horiz | (spread << 8) | (spread >> 8);
        sq += 1;
    }
    table
}

const fn compute_pawn_attacks(white: bool) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        table[sq] = if white {
            ((b & NOT_FILE_A) << 7) | ((b & NOT_FILE_H) << 9)
        } else {
            ((b & NOT_FILE_H) >> 7) | ((b & NOT_FILE_A) >> 9)
        };
        sq += 1;
    }
    table
}

const fn compute_file_masks_ex() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        table[sq] = (FILE_A << (sq & 7)) & !(1u64 << sq);
        sq += 1;
    }
    table
}

const fn compute_diag_masks_ex() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let r = (sq >> 3) as i32;
        let f = (sq & 7) as i32;
        let mut mask = 0u64;
        let mut nr = 0;
        while nr < 8 {
            let nf = f + (nr - r);
            if nf >= 0 && nf < 8 {
                let target = (nr * 8 + nf) as usize;
                if target != sq {
                    mask |= 1u64 << target;
                }
            }
            nr += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn compute_antidiag_masks_ex() -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let r = (sq >> 3) as i32;
        let f = (sq & 7) as i32;
        let mut mask = 0u64;
        let mut nr = 0;
        while nr < 8 {
            let nf = f - (nr - r);
            if nf >= 0 && nf < 8 {
                let target = (nr * 8 + nf) as usize;
                if target != sq {
                    mask |= 1u64 << target;
                }
            }
            nr += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn compute_rank_attacks() -> [[u8; 64]; 8] {
    let mut table = [[0u8; 64]; 8];
    let mut file = 0usize;
    while file < 8 {
        let mut inner = 0usize;
        while inner < 64 {
            let occ = (inner as u8) << 1;
            let mut att = 0u8;
            // East
            let mut f = file as i32 + 1;
            while f < 8 {
                att |= 1u8 << f;
                if (occ & (1u8 << f)) != 0 {
                    break;
                }
                f += 1;
            }
            // West
            f = file as i32 - 1;
            while f >= 0 {
                att |= 1u8 << f;
                if (occ & (1u8 << f)) != 0 {
                    break;
                }
                f -= 1;
            }
            table[file][inner] = att;
            inner += 1;
        }
        file += 1;
    }
    table
}

pub const KNIGHT_ATTACKS: [u64; 64] = compute_knight_attacks();
pub const KING_ATTACKS: [u64; 64] = compute_king_attacks();
pub const WHITE_PAWN_ATTACKS: [u64; 64] = compute_pawn_attacks(true);
pub const BLACK_PAWN_ATTACKS: [u64; 64] = compute_pawn_attacks(false);

const FILE_MASKS_EX: [u64; 64] = compute_file_masks_ex();
const DIAG_MASKS_EX: [u64; 64] = compute_diag_masks_ex();
const ANTIDIAG_MASKS_EX: [u64; 64] = compute_antidiag_masks_ex();
const RANK_ATTACKS: [[u8; 64]; 8] = compute_rank_attacks();

/// Hyperbola Quintessence along any mask with at most one bit per rank.
#[inline(always)]
fn hq_attacks(sq: usize, occ: u64, mask_ex: u64) -> u64 {
    let s = 1u64 << sq;
    let forward = occ & mask_ex;
    let reverse = forward.swap_bytes();
    let f = forward.wrapping_sub(s.wrapping_mul(2));
    let r = reverse.wrapping_sub(s.swap_bytes().wrapping_mul(2));
    (f ^ r.swap_bytes()) & mask_ex
}

#[inline(always)]
pub fn rank_attacks(sq: usize, occ: u64) -> u64 {
    let rank_shift = sq & !7;
    let inner = ((occ >> (rank_shift + 1)) & 0x3F) as usize;
    (RANK_ATTACKS[sq & 7][inner] as u64) << rank_shift
}

#[inline(always)]
pub fn file_attacks(sq: usize, occ: u64) -> u64 {
    hq_attacks(sq, occ, FILE_MASKS_EX[sq])
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    hq_attacks(sq, occ, DIAG_MASKS_EX[sq]) | hq_attacks(sq, occ, ANTIDIAG_MASKS_EX[sq])
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    rank_attacks(sq, occ) | file_attacks(sq, occ)
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

#[inline(always)]
pub fn pawn_attacks(white: bool, sq: usize) -> u64 {
    if white {
        WHITE_PAWN_ATTACKS[sq]
    } else {
        BLACK_PAWN_ATTACKS[sq]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
        let mut att = 0u64;
        let r0 = (sq >> 3) as i32;
        let f0 = (sq & 7) as i32;
        for &(dr, df) in dirs {
            let mut r = r0 + dr;
            let mut f = f0 + df;
            while (0..8).contains(&r) && (0..8).contains(&f) {
                let target = (r * 8 + f) as usize;
                att |= 1u64 << target;
                if (occ & (1u64 << target)) != 0 {
                    break;
                }
                r += dr;
                f += df;
            }
        }
        att
    }

    #[test]
    fn sliding_attacks_match_ray_casting() {
        const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
        const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for sq in 0..64 {
            for case in 0..64 {
                let occ = match case {
                    0 => 0u64,
                    1 => u64::MAX,
                    2 => 1u64 << sq,
                    _ => next() & next(),
                };
                assert_eq!(
                    rook_attacks(sq, occ),
                    ray_attacks(sq, occ, &ROOK_DIRS),
                    "rook mismatch sq={sq} occ={occ:#x}"
                );
                assert_eq!(
                    bishop_attacks(sq, occ),
                    ray_attacks(sq, occ, &BISHOP_DIRS),
                    "bishop mismatch sq={sq} occ={occ:#x}"
                );
            }
        }
    }
}
