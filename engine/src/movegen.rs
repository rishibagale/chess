//! Legal and pseudo-legal move generation.

use crate::bitboard::{
    bishop_attacks, pawn_attacks, pop_lsb, queen_attacks, rook_attacks, sq_bb, KING_ATTACKS,
    KNIGHT_ATTACKS, RANK_2, RANK_7,
};
use crate::position::{
    Color, GameStatus, Move, MoveFlag, PieceType, Position, CASTLE_BK, CASTLE_BQ, CASTLE_WK,
    CASTLE_WQ,
};

pub const MAX_MOVES: usize = 256;

pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: usize, to: usize, capture: bool, only_queen: bool) {
    if capture {
        list.push(Move::new(from, to, MoveFlag::PromoCapQ));
        if !only_queen {
            list.push(Move::new(from, to, MoveFlag::PromoCapR));
            list.push(Move::new(from, to, MoveFlag::PromoCapB));
            list.push(Move::new(from, to, MoveFlag::PromoCapN));
        }
    } else {
        list.push(Move::new(from, to, MoveFlag::PromoQ));
        if !only_queen {
            list.push(Move::new(from, to, MoveFlag::PromoR));
            list.push(Move::new(from, to, MoveFlag::PromoB));
            list.push(Move::new(from, to, MoveFlag::PromoN));
        }
    }
}

pub fn generate_pseudo_legal<const CAPTURES_ONLY: bool>(pos: &Position, list: &mut MoveList) {
    list.clear();
    let us = pos.side;
    let them = us.flip();
    let us_idx = us.index();
    let occ_us = pos.occ_by_color[us_idx];
    let occ_them = pos.occ_by_color[them.index()];
    let occ_all = pos.occ_all;
    let empty = !occ_all;
    let targets = if CAPTURES_ONLY { occ_them } else { !occ_us };

    // Pawns
    let pawns = pos.pieces[us_idx][PieceType::Pawn.index()];
    if us == Color::White {
        let promo_pawns = pawns & RANK_7;
        let normal_pawns = pawns & !RANK_7;

        // Quiet pushes
        let mut push1 = (normal_pawns << 8) & empty;
        let mut push2 = ((push1 & (RANK_2 << 8)) << 8) & empty;
        if !CAPTURES_ONLY {
            while push1 != 0 {
                let to = pop_lsb(&mut push1);
                list.push(Move::new(to - 8, to, MoveFlag::Quiet));
            }
            while push2 != 0 {
                let to = pop_lsb(&mut push2);
                list.push(Move::new(to - 16, to, MoveFlag::DoublePawn));
            }
        }

        // Promotion pushes (always generate queen promo in qsearch)
        let mut promo_push = (promo_pawns << 8) & empty;
        while promo_push != 0 {
            let to = pop_lsb(&mut promo_push);
            push_promotions(list, to - 8, to, false, CAPTURES_ONLY);
        }

        // Captures
        let mut cap_left = ((normal_pawns & !crate::bitboard::FILE_A) << 7) & occ_them;
        let mut cap_right = ((normal_pawns & !crate::bitboard::FILE_H) << 9) & occ_them;
        while cap_left != 0 {
            let to = pop_lsb(&mut cap_left);
            list.push(Move::new(to - 7, to, MoveFlag::Capture));
        }
        while cap_right != 0 {
            let to = pop_lsb(&mut cap_right);
            list.push(Move::new(to - 9, to, MoveFlag::Capture));
        }

        // Promo captures
        let mut p_cap_left = ((promo_pawns & !crate::bitboard::FILE_A) << 7) & occ_them;
        let mut p_cap_right = ((promo_pawns & !crate::bitboard::FILE_H) << 9) & occ_them;
        while p_cap_left != 0 {
            let to = pop_lsb(&mut p_cap_left);
            push_promotions(list, to - 7, to, true, CAPTURES_ONLY);
        }
        while p_cap_right != 0 {
            let to = pop_lsb(&mut p_cap_right);
            push_promotions(list, to - 9, to, true, CAPTURES_ONLY);
        }
    } else {
        let promo_pawns = pawns & RANK_2;
        let normal_pawns = pawns & !RANK_2;

        // Quiet pushes
        let mut push1 = (normal_pawns >> 8) & empty;
        let mut push2 = ((push1 & (RANK_7 >> 8)) >> 8) & empty;
        if !CAPTURES_ONLY {
            while push1 != 0 {
                let to = pop_lsb(&mut push1);
                list.push(Move::new(to + 8, to, MoveFlag::Quiet));
            }
            while push2 != 0 {
                let to = pop_lsb(&mut push2);
                list.push(Move::new(to + 16, to, MoveFlag::DoublePawn));
            }
        }

        // Promotion pushes
        let mut promo_push = (promo_pawns >> 8) & empty;
        while promo_push != 0 {
            let to = pop_lsb(&mut promo_push);
            push_promotions(list, to + 8, to, false, CAPTURES_ONLY);
        }

        // Captures
        let mut cap_left = ((normal_pawns & !crate::bitboard::FILE_H) >> 7) & occ_them;
        let mut cap_right = ((normal_pawns & !crate::bitboard::FILE_A) >> 9) & occ_them;
        while cap_left != 0 {
            let to = pop_lsb(&mut cap_left);
            list.push(Move::new(to + 7, to, MoveFlag::Capture));
        }
        while cap_right != 0 {
            let to = pop_lsb(&mut cap_right);
            list.push(Move::new(to + 9, to, MoveFlag::Capture));
        }

        // Promo captures
        let mut p_cap_left = ((promo_pawns & !crate::bitboard::FILE_H) >> 7) & occ_them;
        let mut p_cap_right = ((promo_pawns & !crate::bitboard::FILE_A) >> 9) & occ_them;
        while p_cap_left != 0 {
            let to = pop_lsb(&mut p_cap_left);
            push_promotions(list, to + 7, to, true, CAPTURES_ONLY);
        }
        while p_cap_right != 0 {
            let to = pop_lsb(&mut p_cap_right);
            push_promotions(list, to + 9, to, true, CAPTURES_ONLY);
        }
    }

    // En passant
    if let Some(ep) = pos.ep_sq {
        let ep_sq = ep as usize;
        let mut attackers = pawn_attacks(us == Color::Black, ep_sq) & pawns;
        while attackers != 0 {
            let from = pop_lsb(&mut attackers);
            list.push(Move::new(from, ep_sq, MoveFlag::EnPassant));
        }
    }

    // Knights
    let mut knights = pos.pieces[us_idx][PieceType::Knight.index()];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = KNIGHT_ATTACKS[from] & targets;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & sq_bb(to)) != 0 {
                MoveFlag::Capture
            } else {
                MoveFlag::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Bishops
    let mut bishops = pos.pieces[us_idx][PieceType::Bishop.index()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = bishop_attacks(from, occ_all) & targets;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & sq_bb(to)) != 0 {
                MoveFlag::Capture
            } else {
                MoveFlag::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Rooks
    let mut rooks = pos.pieces[us_idx][PieceType::Rook.index()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = rook_attacks(from, occ_all) & targets;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & sq_bb(to)) != 0 {
                MoveFlag::Capture
            } else {
                MoveFlag::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // Queens
    let mut queens = pos.pieces[us_idx][PieceType::Queen.index()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = queen_attacks(from, occ_all) & targets;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & sq_bb(to)) != 0 {
                MoveFlag::Capture
            } else {
                MoveFlag::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // King
    let ksq = pos.king_sq(us);
    let mut katt = KING_ATTACKS[ksq] & targets;
    while katt != 0 {
        let to = pop_lsb(&mut katt);
        let flag = if (occ_them & sq_bb(to)) != 0 {
            MoveFlag::Capture
        } else {
            MoveFlag::Quiet
        };
        list.push(Move::new(ksq, to, flag));
    }

    // Castling
    if !CAPTURES_ONLY && !pos.in_check(us) {
        if us == Color::White {
            if (pos.castling & CASTLE_WK) != 0
                && (occ_all & (sq_bb(5) | sq_bb(6))) == 0
                && !pos.is_square_attacked(5, them)
                && !pos.is_square_attacked(6, them)
            {
                list.push(Move::new(4, 6, MoveFlag::KingCastle));
            }
            if (pos.castling & CASTLE_WQ) != 0
                && (occ_all & (sq_bb(1) | sq_bb(2) | sq_bb(3))) == 0
                && !pos.is_square_attacked(3, them)
                && !pos.is_square_attacked(2, them)
            {
                list.push(Move::new(4, 2, MoveFlag::QueenCastle));
            }
        } else {
            if (pos.castling & CASTLE_BK) != 0
                && (occ_all & (sq_bb(61) | sq_bb(62))) == 0
                && !pos.is_square_attacked(61, them)
                && !pos.is_square_attacked(62, them)
            {
                list.push(Move::new(60, 62, MoveFlag::KingCastle));
            }
            if (pos.castling & CASTLE_BQ) != 0
                && (occ_all & (sq_bb(57) | sq_bb(58) | sq_bb(59))) == 0
                && !pos.is_square_attacked(59, them)
                && !pos.is_square_attacked(58, them)
            {
                list.push(Move::new(60, 58, MoveFlag::QueenCastle));
            }
        }
    }
}

pub fn generate_legal(pos: &mut Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal::<false>(pos, &mut pseudo);
    list.clear();
    for &mv in pseudo.as_slice() {
        if pos.make_move(mv, None) {
            pos.unmake_move(None);
            list.push(mv);
        }
    }
}

pub fn find_legal_move_uci(pos: &mut Position, uci: &str) -> Option<Move> {
    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    legal.as_slice().iter().copied().find(|m| m.to_uci() == uci)
}

pub fn format_move_san(pos: &mut Position, mv: Move) -> alloc::string::String {
    use crate::bitboard::{file_of, rank_of};
    use alloc::string::String;

    let flag = mv.flag();
    let mut s = String::with_capacity(8);
    if flag == MoveFlag::KingCastle {
        s.push_str("O-O");
    } else if flag == MoveFlag::QueenCastle {
        s.push_str("O-O-O");
    } else {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let piece = match pos.board[from] {
            Some(p) => p,
            None => return mv.to_uci(),
        };
        let is_cap = mv.is_capture();

        if piece.kind == PieceType::Pawn {
            if is_cap {
                s.push((b'a' + file_of(from) as u8) as char);
                s.push('x');
            }
        } else {
            s.push(match piece.kind {
                PieceType::Knight => 'N',
                PieceType::Bishop => 'B',
                PieceType::Rook => 'R',
                PieceType::Queen => 'Q',
                PieceType::King => 'K',
                PieceType::Pawn => unreachable!(),
            });
            let mut legal = MoveList::new();
            generate_legal(pos, &mut legal);
            let mut same_piece = false;
            let mut same_file = false;
            let mut same_rank = false;
            for &other in legal.as_slice() {
                if other == mv || other.to_sq() != to {
                    continue;
                }
                if pos.board[other.from_sq()].map(|p| p.kind) == Some(piece.kind) {
                    same_piece = true;
                    if file_of(other.from_sq()) == file_of(from) {
                        same_file = true;
                    }
                    if rank_of(other.from_sq()) == rank_of(from) {
                        same_rank = true;
                    }
                }
            }
            if same_piece {
                if !same_file {
                    s.push((b'a' + file_of(from) as u8) as char);
                } else if !same_rank {
                    s.push((b'1' + rank_of(from) as u8) as char);
                } else {
                    s.push((b'a' + file_of(from) as u8) as char);
                    s.push((b'1' + rank_of(from) as u8) as char);
                }
            }
            if is_cap {
                s.push('x');
            }
        }

        s.push((b'a' + file_of(to) as u8) as char);
        s.push((b'1' + rank_of(to) as u8) as char);

        if let Some(promo) = mv.promotion_piece() {
            s.push('=');
            s.push(promo.promo_char().to_ascii_uppercase());
        }
    }

    if pos.make_move(mv, None) {
        if pos.in_check(pos.side) {
            let mut replies = MoveList::new();
            generate_legal(pos, &mut replies);
            s.push(if replies.is_empty() { '#' } else { '+' });
        }
        pos.unmake_move(None);
    }

    s
}

pub fn format_pv_san(pos: &Position, pv: &[Move]) -> alloc::vec::Vec<alloc::string::String> {
    let mut temp = pos.clone();
    let mut out = alloc::vec::Vec::with_capacity(pv.len());
    for &mv in pv {
        if mv.is_none() {
            break;
        }
        let san = format_move_san(&mut temp, mv);
        if !temp.make_move(mv, None) {
            break;
        }
        out.push(san);
    }
    out
}

pub fn game_status(pos: &mut Position) -> GameStatus {
    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    if legal.is_empty() {
        return if pos.in_check(pos.side) {
            GameStatus::Checkmate
        } else {
            GameStatus::Stalemate
        };
    }
    if pos.halfmove >= 100 {
        return GameStatus::DrawFifty;
    }
    if pos.repetition_count() >= 3 {
        return GameStatus::DrawRepetition;
    }
    if pos.is_insufficient_material() {
        return GameStatus::DrawInsufficient;
    }
    GameStatus::Ongoing
}

pub fn perft(pos: &mut Position, depth: u8) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut pseudo = MoveList::new();
    generate_pseudo_legal::<false>(pos, &mut pseudo);
    if depth == 1 {
        let mut count = 0u64;
        for &mv in pseudo.as_slice() {
            if pos.make_move(mv, None) {
                count += 1;
                pos.unmake_move(None);
            }
        }
        return count;
    }
    let mut nodes = 0u64;
    for &mv in pseudo.as_slice() {
        if pos.make_move(mv, None) {
            nodes += perft(pos, depth - 1);
            pos.unmake_move(None);
        }
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::START_FEN;

    #[test]
    fn perft_suite() {
        let cases: &[(&str, &[(u8, u64)])] = &[
            (START_FEN, &[(1, 20), (2, 400), (3, 8_902), (4, 197_281)]),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                &[(1, 48), (2, 2_039), (3, 97_862)],
            ),
            (
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                &[(1, 14), (2, 191), (3, 2_812), (4, 43_238)],
            ),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                &[(1, 6), (2, 264), (3, 9_467)],
            ),
            (
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
                &[(1, 44), (2, 1_486), (3, 62_379)],
            ),
            (
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                &[(1, 46), (2, 2_079), (3, 89_890)],
            ),
        ];

        for &(fen, depths) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let orig_hash = pos.hash;
            for &(depth, expected) in depths {
                assert_eq!(perft(&mut pos, depth), expected, "FEN={fen} depth={depth}");
                assert_eq!(pos.to_fen(), fen, "FEN corrupted after perft");
                assert_eq!(pos.hash, orig_hash, "hash corrupted after perft");
                assert_eq!(pos.hash, pos.compute_hash(), "hash mismatch after perft");
            }
        }
    }
}
