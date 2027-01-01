#![cfg_attr(not(any(test, feature = "std")), no_std)]

extern crate alloc;

pub mod bitboard;
pub mod eval;
pub mod movegen;
pub mod nnue;
pub mod position;
pub mod search;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub use eval::EvalMode;
pub use nnue::{NnueError, NnueNetwork};
pub use position::{Color, GameStatus, Move, MoveFlag, Piece, PieceType, Position, START_FEN};
pub use search::{PvLine, SearchInfo, SearchLimits, SearchResult, SearchSession, Searcher};
