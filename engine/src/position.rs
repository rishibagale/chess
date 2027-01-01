//! Board state, Zobrist hashing, FEN I/O, and incremental make/unmake.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::bitboard::{
    bishop_attacks, file_of, flip_rank, pawn_attacks, pop_lsb, queen_attacks, rank_of,
    rook_attacks, sq_bb, KING_ATTACKS, KNIGHT_ATTACKS,
};
use crate::nnue::{AccumulatorStack, NnueNetwork};

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
pub const MAX_PLY: usize = 128;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn from_index(idx: usize) -> Option<PieceType> {
        match idx {
            0 => Some(PieceType::Pawn),
            1 => Some(PieceType::Knight),
            2 => Some(PieceType::Bishop),
            3 => Some(PieceType::Rook),
            4 => Some(PieceType::Queen),
            5 => Some(PieceType::King),
            _ => None,
        }
    }

    pub const fn promo_char(self) -> char {
        match self {
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            _ => ' ',
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub color: Color,
    pub kind: PieceType,
}

impl Piece {
    #[inline(always)]
    pub const fn new(color: Color, kind: PieceType) -> Self {
        Self { color, kind }
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.color.index() * 6 + self.kind.index()
    }

    pub const fn to_char(self) -> char {
        let base = match self.kind {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
        };
        match self.color {
            Color::White => base.to_ascii_uppercase(),
            Color::Black => base,
        }
    }

    pub const fn from_char(c: char) -> Option<Piece> {
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        let kind = match c.to_ascii_lowercase() {
            'p' => PieceType::Pawn,
            'n' => PieceType::Knight,
            'b' => PieceType::Bishop,
            'r' => PieceType::Rook,
            'q' => PieceType::Queen,
            'k' => PieceType::King,
            _ => return None,
        };
        Some(Piece::new(color, kind))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MoveFlag {
    Quiet = 0,
    DoublePawn = 1,
    KingCastle = 2,
    QueenCastle = 3,
    Capture = 4,
    EnPassant = 5,
    PromoN = 8,
    PromoB = 9,
    PromoR = 10,
    PromoQ = 11,
    PromoCapN = 12,
    PromoCapB = 13,
    PromoCapR = 14,
    PromoCapQ = 15,
}

impl MoveFlag {
    #[inline(always)]
    pub const fn from_u16(bits: u16) -> Self {
        match bits & 0xF {
            1 => MoveFlag::DoublePawn,
            2 => MoveFlag::KingCastle,
            3 => MoveFlag::QueenCastle,
            4 => MoveFlag::Capture,
            5 => MoveFlag::EnPassant,
            8 => MoveFlag::PromoN,
            9 => MoveFlag::PromoB,
            10 => MoveFlag::PromoR,
            11 => MoveFlag::PromoQ,
            12 => MoveFlag::PromoCapN,
            13 => MoveFlag::PromoCapB,
            14 => MoveFlag::PromoCapR,
            15 => MoveFlag::PromoCapQ,
            _ => MoveFlag::Quiet,
        }
    }
}

/// Bit-packed move: `from: 6 | to: 6 | flag: 4`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flag: MoveFlag) -> Self {
        Self((from as u16) | ((to as u16) << 6) | ((flag as u16) << 12))
    }

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn from_sq(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn to_sq(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn flag(self) -> MoveFlag {
        MoveFlag::from_u16(self.0 >> 12)
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.0 & 0x4000) != 0
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.0 & 0x8000) != 0
    }

    #[inline(always)]
    pub const fn promotion_piece(self) -> Option<PieceType> {
        if !self.is_promotion() {
            return None;
        }
        match (self.0 >> 12) & 0x3 {
            0 => Some(PieceType::Knight),
            1 => Some(PieceType::Bishop),
            2 => Some(PieceType::Rook),
            _ => Some(PieceType::Queen),
        }
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return String::from("0000");
        }
        let from = self.from_sq();
        let to = self.to_sq();
        let mut s = String::with_capacity(5);
        s.push((b'a' + file_of(from) as u8) as char);
        s.push((b'1' + rank_of(from) as u8) as char);
        s.push((b'a' + file_of(to) as u8) as char);
        s.push((b'1' + rank_of(to) as u8) as char);
        if let Some(promo) = self.promotion_piece() {
            s.push(promo.promo_char());
        }
        s
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GameStatus {
    Ongoing,
    Checkmate,
    Stalemate,
    DrawFifty,
    DrawRepetition,
    DrawInsufficient,
}

impl GameStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            GameStatus::Ongoing => "ongoing",
            GameStatus::Checkmate => "checkmate",
            GameStatus::Stalemate => "stalemate",
            GameStatus::DrawFifty => "draw_fifty",
            GameStatus::DrawRepetition => "draw_repetition",
            GameStatus::DrawInsufficient => "draw_insufficient",
        }
    }
}

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

/// Castling mask cleared whenever a piece leaves or arrives on a given square.
const fn compute_castle_mask() -> [u8; 64] {
    let mut m = [0x0Fu8; 64];
    m[0] &= !CASTLE_WQ; // a1
    m[4] &= !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] &= !CASTLE_WK; // h1
    m[56] &= !CASTLE_BQ; // a8
    m[60] &= !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] &= !CASTLE_BK; // h8
    m
}

const CASTLE_MASK: [u8; 64] = compute_castle_mask();

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct ZobristKeys {
    pieces: [[u64; 64]; 12],
    castling: [u64; 16],
    ep_file: [u64; 8],
    side: u64,
}

const fn compute_zobrist() -> ZobristKeys {
    let mut s = 0x517C_C1B7_2722_0A95u64;
    let mut pieces = [[0u64; 64]; 12];
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            pieces[p][sq] = splitmix64(&mut s);
            sq += 1;
        }
        p += 1;
    }
    let mut castling = [0u64; 16];
    let mut c = 0;
    while c < 16 {
        castling[c] = splitmix64(&mut s);
        c += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        ep_file[f] = splitmix64(&mut s);
        f += 1;
    }
    let side = splitmix64(&mut s);
    ZobristKeys {
        pieces,
        castling,
        ep_file,
        side,
    }
}

const ZOBRIST: ZobristKeys = compute_zobrist();

#[derive(Copy, Clone, Debug)]
pub struct UndoState {
    pub mv: Move,
    pub captured: Option<Piece>,
    pub castling: u8,
    pub ep_sq: Option<u8>,
    pub halfmove: u16,
    pub hash: u64,
}

#[derive(Clone)]
pub struct Position {
    pub pieces: [[u64; 6]; 2],
    pub occ_by_color: [u64; 2],
    pub occ_all: u64,
    pub board: [Option<Piece>; 64],
    pub side: Color,
    pub castling: u8,
    pub ep_sq: Option<u8>,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub history: Vec<UndoState>,
    pub hash_history: Vec<u64>,
}

impl Default for Position {
    fn default() -> Self {
        Self::start_pos()
    }
}

impl Position {
    pub fn start_pos() -> Self {
        Self::from_fen(START_FEN).expect("built-in start FEN is valid")
    }

    pub fn empty() -> Self {
        Self {
            pieces: [[0; 6]; 2],
            occ_by_color: [0; 2],
            occ_all: 0,
            board: [None; 64],
            side: Color::White,
            castling: 0,
            ep_sq: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            history: Vec::with_capacity(256),
            hash_history: Vec::with_capacity(256),
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, &'static str> {
        let mut parts = fen.split_whitespace();
        let placement = parts.next().ok_or("missing piece placement")?;
        let side_str = parts.next().ok_or("missing side to move")?;
        let castle_str = parts.next().unwrap_or("-");
        let ep_str = parts.next().unwrap_or("-");
        let half_str = parts.next().unwrap_or("0");
        let full_str = parts.next().unwrap_or("1");

        let mut pos = Self::empty();
        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err("piece placement must have 8 ranks");
        }

        for (i, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - i;
            let mut file = 0usize;
            for ch in rank_str.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    if digit == 0 || digit > 8 {
                        return Err("invalid empty square digit in FEN");
                    }
                    file += digit as usize;
                } else if let Some(piece) = Piece::from_char(ch) {
                    if file >= 8 {
                        return Err("rank overflow in FEN");
                    }
                    let sq = rank * 8 + file;
                    pos.put_piece(piece, sq);
                    file += 1;
                } else {
                    return Err("invalid piece character in FEN");
                }
            }
            if file != 8 {
                return Err("rank does not span 8 files");
            }
        }

        if pos.pieces[0][PieceType::King.index()].count_ones() != 1
            || pos.pieces[1][PieceType::King.index()].count_ones() != 1
        {
            return Err("each side must have exactly one king");
        }

        pos.side = match side_str {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("side to move must be 'w' or 'b'"),
        };

        if castle_str != "-" {
            for ch in castle_str.chars() {
                match ch {
                    'K' => pos.castling |= CASTLE_WK,
                    'Q' => pos.castling |= CASTLE_WQ,
                    'k' => pos.castling |= CASTLE_BK,
                    'q' => pos.castling |= CASTLE_BQ,
                    _ => return Err("invalid castling flag in FEN"),
                }
            }
        }

        if ep_str != "-" {
            let bytes = ep_str.as_bytes();
            if bytes.len() != 2
                || !(b'a'..=b'h').contains(&bytes[0])
                || !(b'1'..=b'8').contains(&bytes[1])
            {
                return Err("invalid en passant square in FEN");
            }
            let file = (bytes[0] - b'a') as usize;
            let rank = (bytes[1] - b'1') as usize;
            if rank != 2 && rank != 5 {
                return Err("en passant rank must be 3 or 6");
            }
            pos.ep_sq = Some((rank * 8 + file) as u8);
        }

        pos.halfmove = half_str.parse::<u16>().map_err(|_| "invalid halfmove clock")?;
        pos.fullmove = full_str
            .parse::<u16>()
            .map_err(|_| "invalid fullmove number")?
            .max(1);

        pos.hash = pos.compute_hash();
        pos.hash_history.push(pos.hash);
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(96);
        for rank in (0..8).rev() {
            let mut empty = 0u8;
            for file in 0..8 {
                let sq = rank * 8 + file;
                if let Some(p) = self.board[sq] {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(p.to_char());
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }

        s.push(' ');
        s.push(if self.side == Color::White { 'w' } else { 'b' });
        s.push(' ');

        if self.castling == 0 {
            s.push('-');
        } else {
            if (self.castling & CASTLE_WK) != 0 {
                s.push('K');
            }
            if (self.castling & CASTLE_WQ) != 0 {
                s.push('Q');
            }
            if (self.castling & CASTLE_BK) != 0 {
                s.push('k');
            }
            if (self.castling & CASTLE_BQ) != 0 {
                s.push('q');
            }
        }

        s.push(' ');
        if let Some(ep) = self.ep_sq {
            s.push((b'a' + file_of(ep as usize) as u8) as char);
            s.push((b'1' + rank_of(ep as usize) as u8) as char);
        } else {
            s.push('-');
        }

        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    pub fn put_piece(&mut self, piece: Piece, sq: usize) {
        let bit = sq_bb(sq);
        let c = piece.color.index();
        self.pieces[c][piece.kind.index()] |= bit;
        self.occ_by_color[c] |= bit;
        self.occ_all |= bit;
        self.board[sq] = Some(piece);
    }

    #[inline(always)]
    pub fn remove_piece(&mut self, sq: usize) -> Option<Piece> {
        let piece = self.board[sq]?;
        let not_bit = !sq_bb(sq);
        let c = piece.color.index();
        self.pieces[c][piece.kind.index()] &= not_bit;
        self.occ_by_color[c] &= not_bit;
        self.occ_all &= not_bit;
        self.board[sq] = None;
        Some(piece)
    }

    #[inline(always)]
    pub fn king_sq(&self, color: Color) -> usize {
        self.pieces[color.index()][PieceType::King.index()].trailing_zeros() as usize
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for (sq, slot) in self.board.iter().enumerate() {
            if let Some(p) = slot {
                h ^= ZOBRIST.pieces[p.index()][sq];
            }
        }
        h ^= ZOBRIST.castling[self.castling as usize];
        if let Some(ep) = self.ep_sq {
            h ^= ZOBRIST.ep_file[file_of(ep as usize)];
        }
        if self.side == Color::Black {
            h ^= ZOBRIST.side;
        }
        h
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: usize, by: Color) -> bool {
        let c = by.index();
        let opp_pawns = self.pieces[c][PieceType::Pawn.index()];
        // A piece of color `by` attacks `sq` with pawn attacks matching the opposite side from `sq`.
        if (pawn_attacks(by == Color::Black, sq) & opp_pawns) != 0 {
            return true;
        }
        if (KNIGHT_ATTACKS[sq] & self.pieces[c][PieceType::Knight.index()]) != 0 {
            return true;
        }
        if (KING_ATTACKS[sq] & self.pieces[c][PieceType::King.index()]) != 0 {
            return true;
        }
        let queens = self.pieces[c][PieceType::Queen.index()];
        let bishops = self.pieces[c][PieceType::Bishop.index()] | queens;
        if (bishop_attacks(sq, self.occ_all) & bishops) != 0 {
            return true;
        }
        let rooks = self.pieces[c][PieceType::Rook.index()] | queens;
        (rook_attacks(sq, self.occ_all) & rooks) != 0
    }

    #[inline(always)]
    pub fn in_check(&self, color: Color) -> bool {
        self.is_square_attacked(self.king_sq(color), color.flip())
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let p = &self.pieces[color.index()];
        (p[PieceType::Knight.index()]
            | p[PieceType::Bishop.index()]
            | p[PieceType::Rook.index()]
            | p[PieceType::Queen.index()])
            != 0
    }

    /// Makes a pseudo-legal move. Returns `false` and restores state if own king is left in check.
    pub fn make_move(
        &mut self,
        mv: Move,
        nnue: Option<(&NnueNetwork, &mut AccumulatorStack)>,
    ) -> bool {
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flag = mv.flag();
        let us = self.side;
        let them = us.flip();

        let moving = match self.board[from] {
            Some(p) => p,
            None => return false,
        };

        let mut undo = UndoState {
            mv,
            captured: None,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
        };

        // Remove old EP file hash
        if let Some(ep) = self.ep_sq {
            self.hash ^= ZOBRIST.ep_file[file_of(ep as usize)];
        }
        self.hash ^= ZOBRIST.castling[self.castling as usize];
        self.ep_sq = None;

        // Remove moving piece from `from`
        self.remove_piece(from);
        self.hash ^= ZOBRIST.pieces[moving.index()][from];

        let mut placed = moving;
        let mut ep_cap_sq = None;

        match flag {
            MoveFlag::EnPassant => {
                let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
                let cap = self.remove_piece(cap_sq);
                if let Some(cp) = cap {
                    self.hash ^= ZOBRIST.pieces[cp.index()][cap_sq];
                }
                undo.captured = cap;
                ep_cap_sq = Some(cap_sq);
            }
            MoveFlag::DoublePawn => {
                self.ep_sq = Some(((from + to) / 2) as u8);
            }
            MoveFlag::KingCastle => {
                let (r_from, r_to) = if us == Color::White { (7, 5) } else { (63, 61) };
                let rook = Piece::new(us, PieceType::Rook);
                self.remove_piece(r_from);
                self.put_piece(rook, r_to);
                self.hash ^= ZOBRIST.pieces[rook.index()][r_from];
                self.hash ^= ZOBRIST.pieces[rook.index()][r_to];
            }
            MoveFlag::QueenCastle => {
                let (r_from, r_to) = if us == Color::White { (0, 3) } else { (56, 59) };
                let rook = Piece::new(us, PieceType::Rook);
                self.remove_piece(r_from);
                self.put_piece(rook, r_to);
                self.hash ^= ZOBRIST.pieces[rook.index()][r_from];
                self.hash ^= ZOBRIST.pieces[rook.index()][r_to];
            }
            _ => {
                if let Some(cap) = self.remove_piece(to) {
                    self.hash ^= ZOBRIST.pieces[cap.index()][to];
                    undo.captured = Some(cap);
                }
                if let Some(promo_kind) = mv.promotion_piece() {
                    placed = Piece::new(us, promo_kind);
                }
            }
        }

        // Place piece on `to`
        self.put_piece(placed, to);
        self.hash ^= ZOBRIST.pieces[placed.index()][to];

        // Update castling rights
        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= ZOBRIST.castling[self.castling as usize];
        if let Some(ep) = self.ep_sq {
            self.hash ^= ZOBRIST.ep_file[file_of(ep as usize)];
        }

        // Update clocks
        if moving.kind == PieceType::Pawn || undo.captured.is_some() {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == Color::Black {
            self.fullmove += 1;
        }

        self.side = them;
        self.hash ^= ZOBRIST.side;

        self.history.push(undo);
        self.hash_history.push(self.hash);

        if self.in_check(us) {
            self.unmake_move(None);
            return false;
        }

        // Update NNUE accumulator only for legal moves so illegal attempts do zero SIMD work.
        if let Some((net, acc_stack)) = nnue {
            acc_stack.push_copy();
            let acc = acc_stack.current_mut();
            acc.remove_piece(net, moving, from);
            if let Some(cap) = undo.captured {
                let csq = ep_cap_sq.unwrap_or(to);
                acc.remove_piece(net, cap, csq);
            }
            acc.add_piece(net, placed, to);
            match flag {
                MoveFlag::KingCastle => {
                    let (r_from, r_to) = if us == Color::White { (7, 5) } else { (63, 61) };
                    let rook = Piece::new(us, PieceType::Rook);
                    acc.remove_piece(net, rook, r_from);
                    acc.add_piece(net, rook, r_to);
                }
                MoveFlag::QueenCastle => {
                    let (r_from, r_to) = if us == Color::White { (0, 3) } else { (56, 59) };
                    let rook = Piece::new(us, PieceType::Rook);
                    acc.remove_piece(net, rook, r_from);
                    acc.add_piece(net, rook, r_to);
                }
                _ => {}
            }
        }

        true
    }

    pub fn unmake_move(&mut self, nnue_acc: Option<&mut AccumulatorStack>) -> Option<Move> {
        let undo = self.history.pop()?;
        self.hash_history.pop();
        if let Some(acc_stack) = nnue_acc {
            acc_stack.pop();
        }

        let them = self.side;
        let us = them.flip();
        self.side = us;
        if us == Color::Black {
            self.fullmove -= 1;
        }

        let from = undo.mv.from_sq();
        let to = undo.mv.to_sq();
        let flag = undo.mv.flag();

        let moved_piece = self.remove_piece(to).expect("piece must exist on destination");
        let original = if undo.mv.is_promotion() {
            Piece::new(us, PieceType::Pawn)
        } else {
            moved_piece
        };
        self.put_piece(original, from);

        match flag {
            MoveFlag::EnPassant => {
                let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
                if let Some(cap) = undo.captured {
                    self.put_piece(cap, cap_sq);
                }
            }
            MoveFlag::KingCastle => {
                let (r_from, r_to) = if us == Color::White { (7, 5) } else { (63, 61) };
                self.remove_piece(r_to);
                self.put_piece(Piece::new(us, PieceType::Rook), r_from);
            }
            MoveFlag::QueenCastle => {
                let (r_from, r_to) = if us == Color::White { (0, 3) } else { (56, 59) };
                self.remove_piece(r_to);
                self.put_piece(Piece::new(us, PieceType::Rook), r_from);
            }
            _ => {
                if let Some(cap) = undo.captured {
                    self.put_piece(cap, to);
                }
            }
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        Some(undo.mv)
    }

    pub fn make_null_move(&mut self) -> UndoState {
        let undo = UndoState {
            mv: Move::NONE,
            captured: None,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            hash: self.hash,
        };
        if let Some(ep) = self.ep_sq {
            self.hash ^= ZOBRIST.ep_file[file_of(ep as usize)];
        }
        self.ep_sq = None;
        self.side = self.side.flip();
        self.hash ^= ZOBRIST.side;
        self.halfmove += 1;
        self.history.push(undo);
        self.hash_history.push(self.hash);
        undo
    }

    pub fn unmake_null_move(&mut self) {
        if let Some(undo) = self.history.pop() {
            self.hash_history.pop();
            self.side = self.side.flip();
            self.ep_sq = undo.ep_sq;
            self.halfmove = undo.halfmove;
            self.hash = undo.hash;
        }
    }

    /// Returns `true` if the current position appeared earlier since the last irreversible move.
    pub fn is_repetition(&self) -> bool {
        let len = self.hash_history.len();
        if len < 5 {
            return false;
        }
        let limit = (self.halfmove as usize).min(len - 1);
        let target = self.hash;
        let mut back = 2;
        while back <= limit {
            if self.hash_history[len - 1 - back] == target {
                return true;
            }
            back += 2;
        }
        false
    }

    /// Counts repetitions including the current occurrence (used for 3-fold game status).
    pub fn repetition_count(&self) -> usize {
        let len = self.hash_history.len();
        let limit = (self.halfmove as usize).min(len - 1);
        let target = self.hash;
        let mut count = 1usize;
        let mut back = 2;
        while back <= limit {
            if self.hash_history[len - 1 - back] == target {
                count += 1;
            }
            back += 2;
        }
        count
    }

    pub fn is_insufficient_material(&self) -> bool {
        let wp = self.pieces[0];
        let bp = self.pieces[1];
        if (wp[PieceType::Pawn.index()]
            | bp[PieceType::Pawn.index()]
            | wp[PieceType::Rook.index()]
            | bp[PieceType::Rook.index()]
            | wp[PieceType::Queen.index()]
            | bp[PieceType::Queen.index()])
            != 0
        {
            return false;
        }
        let wn = wp[PieceType::Knight.index()].count_ones();
        let bn = bp[PieceType::Knight.index()].count_ones();
        let wb = wp[PieceType::Bishop.index()].count_ones();
        let bb = bp[PieceType::Bishop.index()].count_ones();
        let total = wn + bn + wb + bb;
        if total <= 1 {
            return true;
        }
        if total == 2 && wn == 0 && bn == 0 && wb == 1 && bb == 1 {
            let w_sq = wp[PieceType::Bishop.index()].trailing_zeros() as usize;
            let b_sq = bp[PieceType::Bishop.index()].trailing_zeros() as usize;
            let w_color = (rank_of(w_sq) + file_of(w_sq)) & 1;
            let b_color = (rank_of(b_sq) + file_of(b_sq)) & 1;
            return w_color == b_color;
        }
        false
    }

    /// Refreshes NNUE accumulator at the top of the stack from scratch.
    pub fn refresh_accumulator(&self, net: &NnueNetwork, acc_stack: &mut AccumulatorStack) {
        acc_stack.reset_to_bias(net);
        let acc = acc_stack.current_mut();
        for (color_idx, kinds) in self.pieces.iter().enumerate() {
            let color = if color_idx == 0 {
                Color::White
            } else {
                Color::Black
            };
            for (kind_idx, &bitboard) in kinds.iter().enumerate() {
                let kind = PieceType::from_index(kind_idx).unwrap();
                let mut bb = bitboard;
                let piece = Piece::new(color, kind);
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    acc.add_piece(net, piece, sq);
                }
            }
        }
    }

    #[inline(always)]
    pub fn nnue_feature_index(perspective: Color, piece: Piece, sq: usize) -> usize {
        let color_rel = usize::from(piece.color != perspective);
        let sq_rel = if perspective == Color::White {
            sq
        } else {
            flip_rank(sq)
        };
        color_rel * 384 + piece.kind.index() * 64 + sq_rel
    }

    #[inline(always)]
    pub fn pawn_attacks_bb(&self, color: Color) -> u64 {
        let mut pawns = self.pieces[color.index()][PieceType::Pawn.index()];
        let mut att = 0u64;
        let white = color == Color::White;
        while pawns != 0 {
            att |= pawn_attacks(white, pop_lsb(&mut pawns));
        }
        att
    }

    #[inline(always)]
    pub fn slider_attacks(&self, kind: PieceType, sq: usize) -> u64 {
        match kind {
            PieceType::Bishop => bishop_attacks(sq, self.occ_all),
            PieceType::Rook => rook_attacks(sq, self.occ_all),
            PieceType::Queen => queen_attacks(sq, self.occ_all),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_round_trip() {
        let fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkb1r/pp1p1pPp/8/2p1pP2/1P1P4/3P4/P1P1P1PP/RNBQKBNR w KQkq e6 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(pos.to_fen(), fen);
            assert_eq!(pos.hash, pos.compute_hash());
        }
    }
}
