//! Iterative-deepening PVS search with TT, NMP, LMR, and quiescence.
//!
//! Search runs on an explicit frame stack so `SearchSession::step(budget_nodes)`
//! can yield cleanly to a Web Worker event loop without `SharedArrayBuffer`.

use alloc::vec;
use alloc::vec::Vec;

use crate::eval::{self, mvv_lva_score};
use crate::movegen::{generate_pseudo_legal, MoveList, MAX_MOVES};
use crate::nnue::{AccumulatorStack, NnueNetwork};
use crate::position::{Move, PieceType, Position, MAX_PLY};

pub const INFINITY: i32 = 32_000;
pub const MATE_SCORE: i32 = 30_000;
pub const MATE_BOUND: i32 = MATE_SCORE - 256;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TtFlag {
    Empty = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

#[derive(Copy, Clone, Debug)]
pub struct TtEntry {
    pub key: u64,
    pub best_move: Move,
    pub score: i16,
    pub depth: i8,
    pub flag: TtFlag,
    pub age: u8,
}

impl Default for TtEntry {
    fn default() -> Self {
        Self {
            key: 0,
            best_move: Move::NONE,
            score: 0,
            depth: -1,
            flag: TtFlag::Empty,
            age: 0,
        }
    }
}

pub struct TranspositionTable {
    entries: Vec<TtEntry>,
    mask: usize,
    pub age: u8,
}

impl TranspositionTable {
    pub fn new_mb(mb: usize) -> Self {
        let entry_size = core::mem::size_of::<TtEntry>().max(1);
        let bytes = mb.max(1) * 1024 * 1024;
        let raw_count = (bytes / entry_size).max(1024);
        let count = raw_count.next_power_of_two() >> if raw_count.is_power_of_two() { 0 } else { 1 };
        let count = count.max(1024);
        Self {
            entries: vec![TtEntry::default(); count],
            mask: count - 1,
            age: 0,
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(TtEntry::default());
        self.age = 0;
    }

    pub fn resize_mb(&mut self, mb: usize) {
        *self = Self::new_mb(mb);
    }

    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        let e = self.entries[(key as usize) & self.mask];
        if e.flag != TtFlag::Empty && e.key == key {
            Some(e)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn store(&mut self, key: u64, best_move: Move, score: i32, depth: i32, flag: TtFlag) {
        let idx = (key as usize) & self.mask;
        let cur = self.entries[idx];
        let depth_i8 = depth.clamp(-128, 127) as i8;
        if cur.flag == TtFlag::Empty
            || cur.key != key
            || cur.age != self.age
            || depth_i8 >= cur.depth
            || flag == TtFlag::Exact
        {
            let keep_move = if !best_move.is_none() || cur.key != key {
                best_move
            } else {
                cur.best_move
            };
            self.entries[idx] = TtEntry {
                key,
                best_move: keep_move,
                score: score.clamp(-INFINITY, INFINITY) as i16,
                depth: depth_i8,
                flag,
                age: self.age,
            };
        }
    }

    pub fn hashfull_permille(&self) -> u32 {
        let sample = self.entries.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let used = self.entries[..sample]
            .iter()
            .filter(|e| e.flag != TtFlag::Empty && e.age == self.age)
            .count();
        ((used * 1000) / sample) as u32
    }
}

#[inline(always)]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score + ply as i32
    } else if score < -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

#[inline(always)]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score - ply as i32
    } else if score < -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

#[inline(always)]
fn mate_from_score(score: i32) -> Option<i32> {
    if score > MATE_BOUND {
        Some((MATE_SCORE - score + 1) / 2)
    } else if score < -MATE_BOUND {
        Some(-((MATE_SCORE + score + 1) / 2))
    } else {
        None
    }
}

#[derive(Copy, Clone, Debug)]
pub struct SearchLimits {
    pub max_depth: u8,
    pub time_ms: u32,
    pub node_limit: u64,
    pub multi_pv: u8,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            max_depth: 12,
            time_ms: 0,
            node_limit: 0,
            multi_pv: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PvLine {
    pub score_cp: i32,
    pub score_mate: Option<i32>,
    pub pv: Vec<Move>,
    pub pv_san: Vec<alloc::string::String>,
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u8,
    pub seldepth: u8,
    pub score_cp: i32,
    pub score_mate: Option<i32>,
    pub nodes: u64,
    pub time_ms: u64,
    pub hashfull: u32,
    pub pv: Vec<Move>,
    pub lines: Vec<PvLine>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub info: SearchInfo,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FramePhase {
    Enter,
    AfterNull,
    PickMove,
    AfterChild,
}

struct SearchFrame {
    alpha: i32,
    beta: i32,
    orig_alpha: i32,
    depth: i32,
    ply: usize,
    is_pv: bool,
    is_qsearch: bool,
    in_check: bool,
    allow_null: bool,
    best_score: i32,
    best_move: Move,
    tt_move: Move,
    moves: MoveList,
    scores: [i32; MAX_MOVES],
    move_idx: usize,
    moves_searched: usize,
    cur_move: Move,
    cur_is_quiet: bool,
    child_zero_window: bool,
    child_reduced: bool,
    phase: FramePhase,
}

impl SearchFrame {
    #[allow(clippy::too_many_arguments)]
    fn new(
        alpha: i32,
        beta: i32,
        depth: i32,
        ply: usize,
        is_pv: bool,
        is_qsearch: bool,
        allow_null: bool,
    ) -> Self {
        Self {
            alpha,
            beta,
            orig_alpha: alpha,
            depth,
            ply,
            is_pv,
            is_qsearch,
            in_check: false,
            allow_null,
            best_score: -INFINITY,
            best_move: Move::NONE,
            tt_move: Move::NONE,
            moves: MoveList::new(),
            scores: [0; MAX_MOVES],
            move_idx: 0,
            moves_searched: 0,
            cur_move: Move::NONE,
            cur_is_quiet: false,
            child_zero_window: false,
            child_reduced: false,
            phase: FramePhase::Enter,
        }
    }
}

pub struct Searcher {
    pub tt: TranspositionTable,
    killers: [[Move; 2]; MAX_PLY + 8],
    history: [[[i32; 64]; 64]; 2],
    pv_table: [[Move; MAX_PLY + 8]; MAX_PLY + 8],
    pv_len: [usize; MAX_PLY + 8],
    lmr: [[i32; 64]; 64],
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Self {
        let mut lmr = [[0i32; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let val = 0.65 + (d as f64).ln() * (m as f64).ln() / 2.25;
                *cell = (val as i32).max(1);
            }
        }
        Self {
            tt: TranspositionTable::new_mb(hash_mb),
            killers: [[Move::NONE; 2]; MAX_PLY + 8],
            history: [[[0; 64]; 64]; 2],
            pv_table: [[Move::NONE; MAX_PLY + 8]; MAX_PLY + 8],
            pv_len: [0; MAX_PLY + 8],
            lmr,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.killers = [[Move::NONE; 2]; MAX_PLY + 8];
        self.history = [[[0; 64]; 64]; 2];
    }

    fn age_heuristics(&mut self) {
        for side in &mut self.history {
            for row in side {
                for val in row {
                    *val /= 2;
                }
            }
        }
    }

    fn score_moves(
        &self,
        pos: &Position,
        moves: &MoveList,
        scores: &mut [i32; MAX_MOVES],
        tt_move: Move,
        ply: usize,
        is_qsearch: bool,
    ) {
        let side_idx = pos.side.index();
        let k0 = if !is_qsearch && ply < MAX_PLY {
            self.killers[ply][0]
        } else {
            Move::NONE
        };
        let k1 = if !is_qsearch && ply < MAX_PLY {
            self.killers[ply][1]
        } else {
            Move::NONE
        };

        for (i, &mv) in moves.as_slice().iter().enumerate() {
            if mv == tt_move {
                scores[i] = 10_000_000;
            } else if mv.is_capture() {
                let attacker = pos.board[mv.from_sq()]
                    .map(|p| p.kind)
                    .unwrap_or(PieceType::Pawn);
                let victim = if let Some(v) = pos.board[mv.to_sq()] {
                    v.kind
                } else {
                    PieceType::Pawn
                };
                let promo_bonus = if mv.is_promotion() { 8000 } else { 0 };
                scores[i] = 1_000_000 + promo_bonus + mvv_lva_score(victim, attacker);
            } else if mv.is_promotion() {
                let p = mv.promotion_piece().unwrap_or(PieceType::Queen);
                scores[i] = 950_000 + (p.index() as i32) * 100;
            } else if mv == k0 {
                scores[i] = 900_000;
            } else if mv == k1 {
                scores[i] = 890_000;
            } else {
                scores[i] = self.history[side_idx][mv.from_sq()][mv.to_sq()];
            }
        }
    }

    #[inline(always)]
    fn record_quiet_cutoff(&mut self, side_idx: usize, ply: usize, mv: Move, depth: i32) {
        if ply < MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
        let bonus = (depth * depth).clamp(1, 400);
        let entry = &mut self.history[side_idx][mv.from_sq()][mv.to_sq()];
        *entry = (*entry + bonus).clamp(-500_000, 500_000);
    }

    #[inline(always)]
    fn copy_pv(&mut self, ply: usize, mv: Move) {
        if ply >= MAX_PLY {
            return;
        }
        self.pv_table[ply][0] = mv;
        let child_len = self.pv_len[ply + 1].min(MAX_PLY - ply - 1);
        for i in 0..child_len {
            self.pv_table[ply][i + 1] = self.pv_table[ply + 1][i];
        }
        self.pv_len[ply] = child_len + 1;
    }

    pub fn search_blocking(
        &mut self,
        pos: &mut Position,
        nnue_net: Option<&NnueNetwork>,
        mut acc: Option<&mut AccumulatorStack>,
        limits: SearchLimits,
    ) -> SearchResult {
        let mut session = SearchSession::new(self, pos, limits);
        while !session.done {
            session.step(self, pos, nnue_net, acc.as_deref_mut(), 16_384, 0);
        }
        session.result(self)
    }
}

/// Resumable iterative-deepening search state supporting Multi-PV.
pub struct SearchSession {
    pub limits: SearchLimits,
    pub done: bool,
    pub stopped: bool,
    pub nodes: u64,
    pub seldepth: u8,
    pub current_depth: u8,
    pub completed_depth: u8,
    pub best_move: Move,
    pub best_score: i32,
    pub best_pv: Vec<Move>,
    pub elapsed_ms: u64,
    stack: Vec<SearchFrame>,
    pending_score: Option<i32>,
    asp_alpha: i32,
    asp_beta: i32,
    asp_delta: i32,
    in_aspiration: bool,
    base_history_len: usize,
    root_best_move_fallback: Move,
    target_pvs: usize,
    pv_index: usize,
    excluded_root: Vec<Move>,
    building_lines: Vec<PvLine>,
    completed_lines: Vec<PvLine>,
}

impl SearchSession {
    pub fn new(searcher: &mut Searcher, pos: &mut Position, limits: SearchLimits) -> Self {
        searcher.tt.new_search();
        searcher.age_heuristics();

        // Capture a legal fallback so even a 1-node stop returns a legal move when one exists.
        let mut legal = MoveList::new();
        crate::movegen::generate_legal(pos, &mut legal);
        let fallback = legal.as_slice().first().copied().unwrap_or(Move::NONE);
        let target_pvs = (limits.multi_pv.clamp(1, 5) as usize).min(legal.len().max(1));

        let mut session = Self {
            limits: SearchLimits {
                max_depth: limits.max_depth.clamp(1, MAX_PLY as u8 - 4),
                time_ms: limits.time_ms,
                node_limit: limits.node_limit,
                multi_pv: target_pvs as u8,
            },
            done: legal.is_empty(),
            stopped: false,
            nodes: 0,
            seldepth: 0,
            current_depth: 0,
            completed_depth: 0,
            best_move: fallback,
            best_score: 0,
            best_pv: if fallback.is_none() {
                Vec::new()
            } else {
                vec![fallback]
            },
            elapsed_ms: 0,
            stack: Vec::with_capacity(MAX_PLY + 8),
            pending_score: None,
            asp_alpha: -INFINITY,
            asp_beta: INFINITY,
            asp_delta: 35,
            in_aspiration: false,
            base_history_len: pos.history.len(),
            root_best_move_fallback: fallback,
            target_pvs,
            pv_index: 0,
            excluded_root: Vec::with_capacity(5),
            building_lines: Vec::with_capacity(5),
            completed_lines: Vec::with_capacity(5),
        };

        if !session.done {
            session.start_next_depth(searcher);
        }
        session
    }

    pub fn stop(&mut self, pos: &mut Position, nnue_acc: Option<&mut AccumulatorStack>) {
        self.stopped = true;
        self.done = true;
        self.unwind_position(pos, nnue_acc);
    }

    fn unwind_position(
        &mut self,
        pos: &mut Position,
        mut nnue_acc: Option<&mut AccumulatorStack>,
    ) {
        while pos.history.len() > self.base_history_len {
            let is_null = pos
                .history
                .last()
                .map(|u| u.mv.is_none())
                .unwrap_or(false);
            if is_null {
                pos.unmake_null_move();
            } else {
                pos.unmake_move(nnue_acc.as_deref_mut());
            }
        }
        self.stack.clear();
        self.pending_score = None;
    }

    fn start_next_depth(&mut self, searcher: &mut Searcher) {
        self.current_depth += 1;
        if self.current_depth > self.limits.max_depth {
            self.done = true;
            return;
        }
        self.pv_index = 0;
        self.excluded_root.clear();
        self.building_lines.clear();
        self.start_root_line(searcher);
    }

    fn start_root_line(&mut self, searcher: &mut Searcher) {
        searcher.pv_len[0] = 0;
        if self.pv_index == 0 && self.current_depth >= 4 && self.best_score.abs() < MATE_BOUND {
            self.asp_delta = 35;
            self.asp_alpha = (self.best_score - self.asp_delta).max(-INFINITY);
            self.asp_beta = (self.best_score + self.asp_delta).min(INFINITY);
            self.in_aspiration = true;
        } else {
            self.asp_alpha = -INFINITY;
            self.asp_beta = INFINITY;
            self.in_aspiration = false;
        }
        self.stack.clear();
        self.pending_score = None;
        self.stack.push(SearchFrame::new(
            self.asp_alpha,
            self.asp_beta,
            self.current_depth as i32,
            0,
            true,
            false,
            false,
        ));
    }

    fn pick_next_move(frame: &mut SearchFrame) -> Option<Move> {
        let len = frame.moves.len();
        if frame.move_idx >= len {
            return None;
        }
        let mut best_i = frame.move_idx;
        let mut best_s = frame.scores[best_i];
        for (i, &score) in frame.scores[..len].iter().enumerate().skip(frame.move_idx + 1) {
            if score > best_s {
                best_s = score;
                best_i = i;
            }
        }
        let slice = frame.moves.as_mut_slice();
        slice.swap(frame.move_idx, best_i);
        frame.scores.swap(frame.move_idx, best_i);
        let mv = slice[frame.move_idx];
        frame.move_idx += 1;
        Some(mv)
    }

    /// Runs up to `budget_nodes` nodes. Returns `true` when search is finished.
    pub fn step(
        &mut self,
        searcher: &mut Searcher,
        pos: &mut Position,
        nnue_net: Option<&NnueNetwork>,
        mut acc: Option<&mut AccumulatorStack>,
        budget_nodes: u32,
        elapsed_ms: u64,
    ) -> bool {
        self.elapsed_ms = elapsed_ms;
        if self.done {
            return true;
        }

        let mut remaining = budget_nodes.max(1);
        while !self.done && remaining > 0 {
            if self.limits.node_limit > 0 && self.nodes >= self.limits.node_limit {
                self.stop(pos, acc.as_deref_mut());
                return true;
            }
            if self.limits.time_ms > 0
                && self.completed_depth >= 1
                && self.elapsed_ms >= self.limits.time_ms as u64
            {
                self.stop(pos, acc.as_deref_mut());
                return true;
            }

            if self.stack.is_empty() {
                let score = self.pending_score.take().unwrap_or(0);
                if self.pv_index == 0
                    && self.in_aspiration
                    && (score <= self.asp_alpha || score >= self.asp_beta)
                {
                    self.asp_delta = (self.asp_delta * 2).min(INFINITY);
                    if self.asp_delta >= 1200 {
                        self.asp_alpha = -INFINITY;
                        self.asp_beta = INFINITY;
                        self.in_aspiration = false;
                    } else {
                        if score <= self.asp_alpha {
                            self.asp_alpha = (score - self.asp_delta).max(-INFINITY);
                        }
                        if score >= self.asp_beta {
                            self.asp_beta = (score + self.asp_delta).min(INFINITY);
                        }
                    }
                    searcher.pv_len[0] = 0;
                    self.stack.push(SearchFrame::new(
                        self.asp_alpha,
                        self.asp_beta,
                        self.current_depth as i32,
                        0,
                        true,
                        false,
                        false,
                    ));
                    continue;
                }

                let pv_count = searcher.pv_len[0];
                let pv_vec = if pv_count > 0 && !searcher.pv_table[0][0].is_none() {
                    searcher.pv_table[0][..pv_count].to_vec()
                } else if self.pv_index == 0 && !self.root_best_move_fallback.is_none() {
                    vec![self.root_best_move_fallback]
                } else {
                    Vec::new()
                };

                if let Some(&root_mv) = pv_vec.first() {
                    let pv_san = crate::movegen::format_pv_san(pos, &pv_vec);
                    self.building_lines.push(PvLine {
                        score_cp: score,
                        score_mate: mate_from_score(score),
                        pv: pv_vec,
                        pv_san,
                    });
                    if !self.excluded_root.contains(&root_mv) {
                        self.excluded_root.push(root_mv);
                    }
                    if self.pv_index == 0 {
                        self.best_move = root_mv;
                        self.best_score = score;
                        self.best_pv = self.building_lines[0].pv.clone();
                    }
                }

                self.pv_index += 1;
                if self.pv_index < self.target_pvs {
                    self.start_root_line(searcher);
                    continue;
                }

                self.building_lines.sort_by(|a, b| b.score_cp.cmp(&a.score_cp));
                self.completed_lines = core::mem::take(&mut self.building_lines);
                self.completed_depth = self.current_depth;

                if let Some(top_line) = self.completed_lines.first() {
                    self.best_score = top_line.score_cp;
                    self.best_pv = top_line.pv.clone();
                    if let Some(&mv) = top_line.pv.first() {
                        self.best_move = mv;
                    }
                }

                // Exit early only when every requested PV line is a proven mate within depth.
                let all_proven_mates = !self.completed_lines.is_empty()
                    && self.completed_lines.len() >= self.target_pvs
                    && self.completed_lines.iter().all(|l| {
                        l.score_cp.abs() > MATE_BOUND
                            && (MATE_SCORE - l.score_cp.abs()) <= self.completed_depth as i32
                    });
                if all_proven_mates && self.completed_depth >= 2 {
                    self.done = true;
                    return true;
                }

                self.start_next_depth(searcher);
                continue;
            }

            let top = self.stack.len() - 1;
            let phase = self.stack[top].phase;

            match phase {
                FramePhase::Enter => {
                    self.nodes += 1;
                    remaining -= 1;

                    let ply = self.stack[top].ply;
                    if ply as u8 > self.seldepth {
                        self.seldepth = ply as u8;
                    }
                    if ply < MAX_PLY {
                        searcher.pv_len[ply] = 0;
                    }

                    if ply >= MAX_PLY - 1 {
                        let acc_ref = acc.as_deref().map(|a| a.current());
                        let eval_cp = eval::evaluate(pos, nnue_net, acc_ref);
                        self.stack.pop();
                        self.pending_score = Some(eval_cp);
                        continue;
                    }

                    let is_qsearch = self.stack[top].is_qsearch;
                    let is_pv = self.stack[top].is_pv;
                    let alpha = self.stack[top].alpha;
                    let beta = self.stack[top].beta;

                    if is_qsearch {
                        let acc_ref = acc.as_deref().map(|a| a.current());
                        let stand_pat = eval::evaluate(pos, nnue_net, acc_ref);
                        if stand_pat >= beta {
                            self.stack.pop();
                            self.pending_score = Some(stand_pat);
                            continue;
                        }
                        self.stack[top].best_score = stand_pat;
                        if stand_pat > alpha {
                            self.stack[top].alpha = stand_pat;
                        }
                        let frame = &mut self.stack[top];
                        generate_pseudo_legal::<true>(pos, &mut frame.moves);
                        searcher.score_moves(
                            pos,
                            &frame.moves,
                            &mut frame.scores,
                            Move::NONE,
                            ply,
                            true,
                        );
                        frame.phase = FramePhase::PickMove;
                        continue;
                    }

                    // Draw checks (never at root)
                    if ply > 0
                        && (pos.halfmove >= 100
                            || pos.is_repetition()
                            || pos.is_insufficient_material())
                    {
                        self.stack.pop();
                        self.pending_score = Some(0);
                        continue;
                    }

                    // Mate distance pruning
                    if ply > 0 {
                        let mate_alpha = alpha.max(-MATE_SCORE + ply as i32);
                        let mate_beta = beta.min(MATE_SCORE - ply as i32 - 1);
                        if mate_alpha >= mate_beta {
                            self.stack.pop();
                            self.pending_score = Some(mate_alpha);
                            continue;
                        }
                        self.stack[top].alpha = mate_alpha;
                        self.stack[top].beta = mate_beta;
                    }

                    let in_check = pos.in_check(pos.side);
                    self.stack[top].in_check = in_check;
                    if in_check {
                        self.stack[top].depth += 1;
                    }
                    let depth = self.stack[top].depth;

                    if depth <= 0 {
                        self.stack[top].is_qsearch = true;
                        continue;
                    }

                    // TT probe
                    let mut tt_move = Move::NONE;
                    if let Some(entry) = searcher.tt.probe(pos.hash) {
                        tt_move = entry.best_move;
                        if !is_pv && entry.depth as i32 >= depth && ply > 0 {
                            let tt_score = score_from_tt(entry.score as i32, ply);
                            let a = self.stack[top].alpha;
                            let b = self.stack[top].beta;
                            match entry.flag {
                                TtFlag::Exact => {
                                    self.stack.pop();
                                    self.pending_score = Some(tt_score);
                                    continue;
                                }
                                TtFlag::Lower if tt_score >= b => {
                                    self.stack.pop();
                                    self.pending_score = Some(tt_score);
                                    continue;
                                }
                                TtFlag::Upper if tt_score <= a => {
                                    self.stack.pop();
                                    self.pending_score = Some(tt_score);
                                    continue;
                                }
                                _ => {}
                            }
                        }
                    }
                    self.stack[top].tt_move = tt_move;

                    let acc_ref = acc.as_deref().map(|a| a.current());
                    let static_eval = if !is_pv && !in_check {
                        Some(eval::evaluate(pos, nnue_net, acc_ref))
                    } else {
                        None
                    };

                    // Reverse futility pruning
                    if let Some(ev) = static_eval {
                        let b = self.stack[top].beta;
                        if depth <= 3
                            && ev - 85 * depth >= b
                            && b.abs() < MATE_BOUND
                            && ev.abs() < MATE_BOUND
                        {
                            self.stack.pop();
                            self.pending_score = Some(ev);
                            continue;
                        }
                    }

                    // Null move pruning (never near mate window)
                    if self.stack[top].allow_null
                        && !is_pv
                        && !in_check
                        && depth >= 3
                        && pos.has_non_pawn_material(pos.side)
                    {
                        if let Some(ev) = static_eval {
                            let b = self.stack[top].beta;
                            if ev >= b && b.abs() < MATE_BOUND && ev.abs() < MATE_BOUND {
                                let r = 2 + depth / 6;
                                pos.make_null_move();
                                self.stack[top].phase = FramePhase::AfterNull;
                                self.stack.push(SearchFrame::new(
                                    -b,
                                    -b + 1,
                                    (depth - 1 - r).max(0),
                                    ply + 1,
                                    false,
                                    false,
                                    false,
                                ));
                                continue;
                            }
                        }
                    }

                    let frame = &mut self.stack[top];
                    generate_pseudo_legal::<false>(pos, &mut frame.moves);
                    // Extend forced single-reply check evasions so deep mating nets stay visible.
                    if in_check
                        && ply > 0
                        && ply < (self.limits.max_depth as usize) * 2 + 6
                        && frame.moves.len() <= 6
                    {
                        let mut legal_replies = 0usize;
                        for &cand in frame.moves.as_slice() {
                            if pos.make_move(cand, None) {
                                legal_replies += 1;
                                pos.unmake_move(None);
                                if legal_replies > 1 {
                                    break;
                                }
                            }
                        }
                        if legal_replies == 1 {
                            frame.depth += 1;
                        }
                    }
                    searcher.score_moves(
                        pos,
                        &frame.moves,
                        &mut frame.scores,
                        tt_move,
                        ply,
                        false,
                    );
                    frame.phase = FramePhase::PickMove;
                }

                FramePhase::AfterNull => {
                    let child_score = self.pending_score.take().unwrap_or(0);
                    pos.unmake_null_move();
                    let score = -child_score;
                    let b = self.stack[top].beta;
                    if score >= b && score < MATE_BOUND {
                        self.stack.pop();
                        self.pending_score = Some(score);
                        continue;
                    }
                    let tt_move = self.stack[top].tt_move;
                    let ply = self.stack[top].ply;
                    let frame = &mut self.stack[top];
                    generate_pseudo_legal::<false>(pos, &mut frame.moves);
                    // Extend forced single-reply check evasions so deep mating nets stay visible.
                    if in_check
                        && ply > 0
                        && ply < (self.limits.max_depth as usize) * 2 + 6
                        && frame.moves.len() <= 6
                    {
                        let mut legal_replies = 0usize;
                        for &cand in frame.moves.as_slice() {
                            if pos.make_move(cand, None) {
                                legal_replies += 1;
                                pos.unmake_move(None);
                                if legal_replies > 1 {
                                    break;
                                }
                            }
                        }
                        if legal_replies == 1 {
                            frame.depth += 1;
                        }
                    }
                    searcher.score_moves(
                        pos,
                        &frame.moves,
                        &mut frame.scores,
                        tt_move,
                        ply,
                        false,
                    );
                    frame.phase = FramePhase::PickMove;
                }

                FramePhase::PickMove => {
                    let is_qsearch = self.stack[top].is_qsearch;
                    let stand_pat = self.stack[top].best_score;
                    let alpha = self.stack[top].alpha;
                    let beta = self.stack[top].beta;
                    let depth = self.stack[top].depth;
                    let ply = self.stack[top].ply;
                    let is_pv = self.stack[top].is_pv;
                    let in_check = self.stack[top].in_check;

                    let mut pushed_child = false;
                    while let Some(mv) = Self::pick_next_move(&mut self.stack[top]) {
                        if ply == 0 && self.excluded_root.contains(&mv) {
                            continue;
                        }
                        // Simple delta pruning in quiescence search
                        if is_qsearch && !mv.is_promotion() {
                            let victim_val = pos.board[mv.to_sq()]
                                .map(|p| match p.kind {
                                    PieceType::Pawn => 100,
                                    PieceType::Knight => 320,
                                    PieceType::Bishop => 330,
                                    PieceType::Rook => 500,
                                    PieceType::Queen => 900,
                                    PieceType::King => 0,
                                })
                                .unwrap_or(100);
                            if stand_pat + victim_val + 200 < alpha {
                                continue;
                            }
                        }

                        let made = match (nnue_net, acc.as_deref_mut()) {
                            (Some(net), Some(a)) => pos.make_move(mv, Some((net, a))),
                            _ => pos.make_move(mv, None),
                        };
                        if !made {
                            continue;
                        }

                        let moves_searched = self.stack[top].moves_searched;
                        let is_quiet = !mv.is_capture() && !mv.is_promotion();
                        self.stack[top].cur_move = mv;
                        self.stack[top].cur_is_quiet = is_quiet;
                        self.stack[top].phase = FramePhase::AfterChild;

                        if is_qsearch {
                            self.stack[top].child_zero_window = false;
                            self.stack[top].child_reduced = false;
                            self.stack.push(SearchFrame::new(
                                -beta,
                                -alpha,
                                0,
                                ply + 1,
                                false,
                                true,
                                false,
                            ));
                        } else if moves_searched == 0 {
                            self.stack[top].child_zero_window = false;
                            self.stack[top].child_reduced = false;
                            self.stack.push(SearchFrame::new(
                                -beta,
                                -alpha,
                                depth - 1,
                                ply + 1,
                                is_pv,
                                false,
                                true,
                            ));
                        } else {
                            let mut reduction = 0;
                            if depth >= 3 && moves_searched >= 3 && !in_check && is_quiet {
                                reduction = searcher.lmr[depth.min(63) as usize]
                                    [moves_searched.min(63)];
                                if is_pv {
                                    reduction = (reduction - 1).max(0);
                                }
                                reduction = reduction.min(depth - 2).max(0);
                            }
                            self.stack[top].child_zero_window = true;
                            self.stack[top].child_reduced = reduction > 0;
                            self.stack.push(SearchFrame::new(
                                -alpha - 1,
                                -alpha,
                                depth - 1 - reduction,
                                ply + 1,
                                false,
                                false,
                                true,
                            ));
                        }
                        pushed_child = true;
                        break;
                    }

                    if !pushed_child {
                        let moves_searched = self.stack[top].moves_searched;
                        let final_score = if is_qsearch {
                            self.stack[top].best_score
                        } else if moves_searched == 0 {
                            if in_check {
                                -MATE_SCORE + ply as i32
                            } else {
                                0
                            }
                        } else {
                            let best_score = self.stack[top].best_score;
                            let best_move = self.stack[top].best_move;
                            let orig_alpha = self.stack[top].orig_alpha;
                            let flag = if best_score <= orig_alpha {
                                TtFlag::Upper
                            } else if best_score >= beta {
                                TtFlag::Lower
                            } else {
                                TtFlag::Exact
                            };
                            if ply > 0 || self.pv_index == 0 {
                                searcher.tt.store(
                                    pos.hash,
                                    best_move,
                                    score_to_tt(best_score, ply),
                                    depth,
                                    flag,
                                );
                            }
                            best_score
                        };
                        self.stack.pop();
                        self.pending_score = Some(final_score);
                    }
                }

                FramePhase::AfterChild => {
                    let score = -self.pending_score.take().unwrap_or(0);
                    let alpha = self.stack[top].alpha;
                    let beta = self.stack[top].beta;
                    let depth = self.stack[top].depth;
                    let ply = self.stack[top].ply;
                    let is_pv = self.stack[top].is_pv;
                    let is_qsearch = self.stack[top].is_qsearch;
                    let mv = self.stack[top].cur_move;
                    let is_quiet = self.stack[top].cur_is_quiet;

                    // Re-search unreduced zero-window if reduced move improved alpha.
                    if self.stack[top].child_reduced && score > alpha {
                        self.stack[top].child_reduced = false;
                        self.stack.push(SearchFrame::new(
                            -alpha - 1,
                            -alpha,
                            depth - 1,
                            ply + 1,
                            false,
                            false,
                            true,
                        ));
                        continue;
                    }

                    // Re-search full window in PV nodes when zero-window beats alpha.
                    if self.stack[top].child_zero_window && is_pv && score > alpha && score < beta {
                        self.stack[top].child_zero_window = false;
                        self.stack.push(SearchFrame::new(
                            -beta,
                            -alpha,
                            depth - 1,
                            ply + 1,
                            true,
                            false,
                            true,
                        ));
                        continue;
                    }

                    // Done with this move; undo it now.
                    pos.unmake_move(acc.as_deref_mut());
                    self.stack[top].moves_searched += 1;

                    if score > self.stack[top].best_score {
                        self.stack[top].best_score = score;
                        if score > alpha {
                            self.stack[top].best_move = mv;
                            self.stack[top].alpha = score;
                            if !is_qsearch {
                                searcher.copy_pv(ply, mv);
                            }
                            if score >= beta {
                                if !is_qsearch {
                                    if is_quiet {
                                        searcher.record_quiet_cutoff(
                                            pos.side.index(),
                                            ply,
                                            mv,
                                            depth,
                                        );
                                    }
                                    if ply > 0 || self.pv_index == 0 {
                                        searcher.tt.store(
                                            pos.hash,
                                            mv,
                                            score_to_tt(score, ply),
                                            depth,
                                            TtFlag::Lower,
                                        );
                                    }
                                }
                                self.stack.pop();
                                self.pending_score = Some(score);
                                continue;
                            }
                        }
                    }
                    self.stack[top].phase = FramePhase::PickMove;
                }
            }
        }

        self.done
    }

    pub fn info(&self, searcher: &Searcher) -> SearchInfo {
        let mut lines = if !self.completed_lines.is_empty() {
            self.completed_lines.clone()
        } else {
            self.building_lines.clone()
        };
        lines.sort_by(|a, b| b.score_cp.cmp(&a.score_cp));
        SearchInfo {
            depth: self.completed_depth,
            seldepth: self.seldepth,
            score_cp: self.best_score,
            score_mate: mate_from_score(self.best_score),
            nodes: self.nodes,
            time_ms: self.elapsed_ms,
            hashfull: searcher.tt.hashfull_permille(),
            pv: self.best_pv.clone(),
            lines,
        }
    }

    pub fn result(&self, searcher: &Searcher) -> SearchResult {
        SearchResult {
            best_move: self.best_move,
            info: self.info(searcher),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_mate_in_one() {
        let mut pos =
            Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(2);
        let res = searcher.search_blocking(
            &mut pos,
            None,
            None,
            SearchLimits {
                max_depth: 4,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 1,
            },
        );
        assert_eq!(res.best_move.to_uci(), "e1e8");
        assert!(res.info.score_cp > MATE_BOUND);
    }

    #[test]
    fn finds_mate_in_two() {
        // 1. Qe8+ Rxe8 2. Rxe8#
        let mut pos =
            Position::from_fen("3r2k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(2);
        let res = searcher.search_blocking(
            &mut pos,
            None,
            None,
            SearchLimits {
                max_depth: 5,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 1,
            },
        );
        assert_eq!(res.best_move.to_uci(), "e2e8");
        assert_eq!(res.info.lines[0].score_mate, Some(2));
        assert_eq!(res.info.lines[0].pv_san[0], "Qe8+");
    }

    #[test]
    fn finds_mate_in_three() {
        // 1. Rxd8+ Rxd8 2. Qe8+ Rxe8 3. Rxe8#
        let mut pos =
            Position::from_fen("1r1r2k1/5ppp/8/8/8/8/4QPPP/3RR1K1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(4);
        let res = searcher.search_blocking(
            &mut pos,
            None,
            None,
            SearchLimits {
                max_depth: 6,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 1,
            },
        );
        assert_eq!(res.best_move.to_uci(), "d1d8");
        assert_eq!(res.info.lines[0].score_mate, Some(3));
        assert_eq!(res.info.lines[0].pv_san[0], "Rxd8+");
    }

    #[test]
    fn multipv_returns_five_distinct_ranked_lines() {
        let fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4";
        let mut pos = Position::from_fen(fen).unwrap();
        let mut searcher = Searcher::new(2);
        let res = searcher.search_blocking(
            &mut pos,
            None,
            None,
            SearchLimits {
                max_depth: 4,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 5,
            },
        );
        assert_eq!(res.info.lines.len(), 5);
        assert_eq!(res.info.lines[0].pv[0].to_uci(), "h5f7");
        assert_eq!(res.info.lines[0].score_mate, Some(1));
        for i in 1..res.info.lines.len() {
            assert!(res.info.lines[i - 1].score_cp >= res.info.lines[i].score_cp);
            for j in 0..i {
                assert_ne!(res.info.lines[i].pv[0], res.info.lines[j].pv[0]);
            }
        }
    }

    #[test]
    fn chunked_search_matches_blocking_and_stops_cleanly() {
        let fen = "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8";
        let mut pos1 = Position::from_fen(fen).unwrap();
        let mut s1 = Searcher::new(2);
        let res1 = s1.search_blocking(
            &mut pos1,
            None,
            None,
            SearchLimits {
                max_depth: 5,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 1,
            },
        );

        let mut pos2 = Position::from_fen(fen).unwrap();
        let mut s2 = Searcher::new(2);
        let mut session = SearchSession::new(
            &mut s2,
            &mut pos2,
            SearchLimits {
                max_depth: 5,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 1,
            },
        );
        while !session.step(&mut s2, &mut pos2, None, None, 256, 0) {}
        let res2 = session.result(&s2);
        assert_eq!(res1.best_move, res2.best_move);
        assert_eq!(res1.info.score_cp, res2.info.score_cp);
        assert_eq!(pos2.to_fen(), fen);

        // Verify mid-search stop restores board completely.
        let mut session_stop = SearchSession::new(
            &mut s2,
            &mut pos2,
            SearchLimits {
                max_depth: 10,
                time_ms: 0,
                node_limit: 0,
                multi_pv: 5,
            },
        );
        session_stop.step(&mut s2, &mut pos2, None, None, 128, 0);
        session_stop.stop(&mut pos2, None);
        assert_eq!(pos2.to_fen(), fen);
        assert_eq!(pos2.hash, pos2.compute_hash());
    }
}
