//! `wasm-bindgen` interface for the browser Web Worker.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use wasm_bindgen::prelude::*;

use crate::eval::{self, EvalMode};
use crate::movegen::{find_legal_move_uci, game_status, generate_legal, MoveList};
use crate::nnue::{AccumulatorStack, NnueNetwork};
use crate::position::{Color, Position};
use crate::search::{SearchLimits, SearchSession, Searcher};

#[wasm_bindgen]
pub struct Engine {
    pos: Position,
    nnue: Option<NnueNetwork>,
    acc: AccumulatorStack,
    searcher: Searcher,
    session: Option<SearchSession>,
    search_start_ms: f64,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let pos = Position::start_pos();
        #[cfg_attr(not(feature = "embedded-nnue"), allow(unused_mut))]
        let mut acc = AccumulatorStack::new();
        #[cfg(feature = "embedded-nnue")]
        let nnue = match NnueNetwork::from_bytes(crate::nnue::EMBEDDED_NNUE_BYTES) {
            Ok(net) => {
                pos.refresh_accumulator(&net, &mut acc);
                Some(net)
            }
            Err(_) => None,
        };
        #[cfg(not(feature = "embedded-nnue"))]
        let nnue = None;

        Self {
            pos,
            nnue,
            acc,
            searcher: Searcher::new(16),
            session: None,
            search_start_ms: 0.0,
        }
    }

    pub fn load_nnue(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.stop_search();
        let net = NnueNetwork::from_bytes(bytes).map_err(|e| JsValue::from_str(&alloc::format!("{e}")))?;
        self.pos.refresh_accumulator(&net, &mut self.acc);
        self.nnue = Some(net);
        self.searcher.clear();
        Ok(())
    }

    pub fn clear_nnue(&mut self) {
        self.stop_search();
        self.nnue = None;
        self.searcher.clear();
    }

    pub fn eval_mode(&self) -> String {
        let mode = if self.nnue.is_some() {
            EvalMode::Nnue
        } else {
            EvalMode::Psqt
        };
        String::from(mode.as_str())
    }

    pub fn set_hash_mb(&mut self, mb: u32) {
        self.stop_search();
        self.searcher.tt.resize_mb(mb.clamp(1, 128) as usize);
    }

    pub fn set_fen(&mut self, fen: &str) -> Result<(), JsValue> {
        self.stop_search();
        let pos = Position::from_fen(fen).map_err(JsValue::from_str)?;
        if let Some(net) = &self.nnue {
            pos.refresh_accumulator(net, &mut self.acc);
        }
        self.pos = pos;
        Ok(())
    }

    pub fn get_fen(&self) -> String {
        self.pos.to_fen()
    }

    pub fn side_to_move(&self) -> String {
        match self.pos.side {
            Color::White => String::from("w"),
            Color::Black => String::from("b"),
        }
    }

    pub fn legal_moves(&mut self) -> Box<[JsValue]> {
        self.stop_search();
        let mut list = MoveList::new();
        generate_legal(&mut self.pos, &mut list);
        let out: Vec<JsValue> = list
            .as_slice()
            .iter()
            .map(|m| JsValue::from_str(&m.to_uci()))
            .collect();
        out.into_boxed_slice()
    }

    pub fn in_check(&self) -> bool {
        self.pos.in_check(self.pos.side)
    }

    pub fn game_status(&mut self) -> String {
        self.stop_search();
        String::from(game_status(&mut self.pos).as_str())
    }

    pub fn make_move_uci(&mut self, uci: &str) -> Result<bool, JsValue> {
        self.stop_search();
        let mv = match find_legal_move_uci(&mut self.pos, uci) {
            Some(m) => m,
            None => return Ok(false),
        };
        let made = match self.nnue.as_ref() {
            Some(net) => self.pos.make_move(mv, Some((net, &mut self.acc))),
            None => self.pos.make_move(mv, None),
        };
        Ok(made)
    }

    pub fn undo_move(&mut self) -> bool {
        self.stop_search();
        let acc_opt = if self.nnue.is_some() {
            Some(&mut self.acc)
        } else {
            None
        };
        self.pos.unmake_move(acc_opt).is_some()
    }

    /// Returns static evaluation in centipawns from White's perspective.
    pub fn get_eval(&self) -> i32 {
        let stm_cp = match self.nnue.as_ref() {
            Some(net) => eval::evaluate(self.pos_ref(), Some(net), Some(self.acc.current())),
            None => eval::evaluate(self.pos_ref(), None, None),
        };
        if self.pos.side == Color::White {
            stm_cp
        } else {
            -stm_cp
        }
    }

    fn pos_ref(&self) -> &Position {
        &self.pos
    }

    pub fn start_search(&mut self, max_depth: u8, time_ms: u32, node_limit: f64, multi_pv: u8) {
        self.stop_search();
        self.search_start_ms = js_sys::Date::now();
        let limits = SearchLimits {
            max_depth,
            time_ms,
            node_limit: if node_limit > 0.0 {
                node_limit as u64
            } else {
                0
            },
            multi_pv: multi_pv.clamp(1, 5),
        };
        let session = SearchSession::new(&mut self.searcher, &mut self.pos, limits);
        self.session = Some(session);
    }

    pub fn search_step(&mut self, budget_nodes: u32) -> JsValue {
        let obj = js_sys::Object::new();
        let Some(session) = self.session.as_mut() else {
            let _ = js_sys::Reflect::set(&obj, &"done".into(), &JsValue::TRUE);
            return obj.into();
        };

        let elapsed_ms = (js_sys::Date::now() - self.search_start_ms).max(0.0) as u64;
        let acc_opt = if self.nnue.is_some() {
            Some(&mut self.acc)
        } else {
            None
        };
        let done = session.step(
            &mut self.searcher,
            &mut self.pos,
            self.nnue.as_ref(),
            acc_opt,
            budget_nodes,
            elapsed_ms,
        );
        let res = session.result(&self.searcher);
        let info = &res.info;

        let nps = if info.time_ms > 0 {
            ((info.nodes as f64) * 1000.0 / (info.time_ms as f64)) as u32
        } else {
            0
        };

        // Report score from White's perspective for the UI eval bar.
        let sign = if self.pos.side == Color::White { 1 } else { -1 };
        let pv_arr = js_sys::Array::new();
        for mv in &info.pv {
            pv_arr.push(&JsValue::from_str(&mv.to_uci()));
        }

        // Convert Multi-PV lines from a cloned root position (safe even mid-search).
        let lines_arr = js_sys::Array::new();
        if !info.lines.is_empty() {
            for line in &info.lines {
                let lo = js_sys::Object::new();
                let uci_arr = js_sys::Array::new();
                for mv in &line.pv {
                    uci_arr.push(&JsValue::from_str(&mv.to_uci()));
                }
                let san_arr = js_sys::Array::new();
                for san in &line.pv_san {
                    san_arr.push(&JsValue::from_str(san));
                }
                let _ = js_sys::Reflect::set(
                    &lo,
                    &"scoreCp".into(),
                    &JsValue::from_f64((line.score_cp * sign) as f64),
                );
                let _ = js_sys::Reflect::set(
                    &lo,
                    &"stmScoreCp".into(),
                    &JsValue::from_f64(line.score_cp as f64),
                );
                match line.score_mate {
                    Some(m) => {
                        let _ = js_sys::Reflect::set(
                            &lo,
                            &"scoreMate".into(),
                            &JsValue::from_f64((m * sign) as f64),
                        );
                        let _ = js_sys::Reflect::set(
                            &lo,
                            &"stmScoreMate".into(),
                            &JsValue::from_f64(m as f64),
                        );
                    }
                    None => {
                        let _ = js_sys::Reflect::set(&lo, &"scoreMate".into(), &JsValue::NULL);
                        let _ = js_sys::Reflect::set(&lo, &"stmScoreMate".into(), &JsValue::NULL);
                    }
                }
                let _ = js_sys::Reflect::set(&lo, &"pv".into(), &uci_arr);
                let _ = js_sys::Reflect::set(&lo, &"pvSan".into(), &san_arr);
                lines_arr.push(&lo);
            }
        }

        let _ = js_sys::Reflect::set(&obj, &"lines".into(), &lines_arr);
        let _ = js_sys::Reflect::set(&obj, &"done".into(), &JsValue::from_bool(done));
        let _ = js_sys::Reflect::set(
            &obj,
            &"bestMove".into(),
            &JsValue::from_str(&res.best_move.to_uci()),
        );
        let _ = js_sys::Reflect::set(&obj, &"depth".into(), &JsValue::from_f64(info.depth as f64));
        let _ = js_sys::Reflect::set(
            &obj,
            &"seldepth".into(),
            &JsValue::from_f64(info.seldepth as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &"scoreCp".into(),
            &JsValue::from_f64((info.score_cp * sign) as f64),
        );
        match info.score_mate {
            Some(m) => {
                let _ = js_sys::Reflect::set(
                    &obj,
                    &"scoreMate".into(),
                    &JsValue::from_f64((m * sign) as f64),
                );
            }
            None => {
                let _ = js_sys::Reflect::set(&obj, &"scoreMate".into(), &JsValue::NULL);
            }
        }
        let _ = js_sys::Reflect::set(&obj, &"nodes".into(), &JsValue::from_f64(info.nodes as f64));
        let _ = js_sys::Reflect::set(&obj, &"nps".into(), &JsValue::from_f64(nps as f64));
        let _ = js_sys::Reflect::set(
            &obj,
            &"timeMs".into(),
            &JsValue::from_f64(info.time_ms as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &"hashfull".into(),
            &JsValue::from_f64(info.hashfull as f64),
        );
        let _ = js_sys::Reflect::set(&obj, &"pv".into(), &pv_arr);
        let _ = js_sys::Reflect::set(
            &obj,
            &"evalMode".into(),
            &JsValue::from_str(if self.nnue.is_some() { "nnue" } else { "psqt" }),
        );

        if done {
            self.session = None;
        }
        obj.into()
    }

    pub fn stop_search(&mut self) {
        if let Some(mut session) = self.session.take() {
            let acc_opt = if self.nnue.is_some() {
                Some(&mut self.acc)
            } else {
                None
            };
            session.stop(&mut self.pos, acc_opt);
        }
    }
}
