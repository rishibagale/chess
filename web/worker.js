// Web Worker hosting the WASM SIMD128 chess engine.
// Runs search in bounded node chunks so `stop` and position changes stay responsive
// without requiring SharedArrayBuffer or COOP/COEP headers.

import init, { Engine } from "./pkg/tiny_nnue_chess.js?v=2";

const CHUNK_NODES = 8192;

let engine = null;
let searchTimer = null;
let searching = false;
let searchToken = 0;

function cancelLoop() {
  searchToken += 1;
  if (searchTimer !== null) {
    clearTimeout(searchTimer);
    searchTimer = null;
  }
  searching = false;
  if (engine) {
    engine.stop_search();
  }
}

function sendState(extra = {}) {
  if (!engine) return;
  self.postMessage({
    type: "state",
    fen: engine.get_fen(),
    side: engine.side_to_move(),
    legalMoves: Array.from(engine.legal_moves()),
    inCheck: engine.in_check(),
    status: engine.game_status(),
    staticEval: engine.get_eval(),
    evalMode: engine.eval_mode(),
    ...extra,
  });
}

function runSearchChunk(token, autoEmitBest) {
  if (!engine || token !== searchToken || !searching) return;

  const info = engine.search_step(CHUNK_NODES);
  self.postMessage({ type: "info", ...info });

  if (info.done) {
    searching = false;
    searchTimer = null;
    if (autoEmitBest) {
      self.postMessage({
        type: "bestmove",
        bestMove: info.bestMove,
        depth: info.depth,
        seldepth: info.seldepth,
        scoreCp: info.scoreCp,
        scoreMate: info.scoreMate,
        nodes: info.nodes,
        nps: info.nps,
        timeMs: info.timeMs,
        hashfull: info.hashfull,
        pv: info.pv,
        lines: info.lines || [],
        evalMode: info.evalMode,
      });
    }
    return;
  }

  searchTimer = setTimeout(() => runSearchChunk(token, autoEmitBest), 0);
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    switch (msg.type) {
      case "init": {
        await init({ module_or_path: new URL("./pkg/tiny_nnue_chess_bg.wasm?v=2", import.meta.url) });
        engine = new Engine();
        if (msg.nnueBytes) {
          engine.load_nnue(new Uint8Array(msg.nnueBytes));
        }
        self.postMessage({
          type: "ready",
          evalMode: engine.eval_mode(),
        });
        sendState();
        break;
      }

      case "set_fen": {
        cancelLoop();
        engine.set_fen(msg.fen);
        sendState();
        break;
      }

      case "make_move": {
        cancelLoop();
        const ok = engine.make_move_uci(msg.uci);
        sendState({ lastMoveOk: ok, lastMove: ok ? msg.uci : null });
        break;
      }

      case "undo": {
        cancelLoop();
        const count = msg.count || 1;
        let undone = 0;
        for (let i = 0; i < count; i += 1) {
          if (engine.undo_move()) undone += 1;
        }
        sendState({ undone });
        break;
      }

      case "legal_moves": {
        sendState();
        break;
      }

      case "get_eval": {
        self.postMessage({
          type: "eval",
          scoreCp: engine.get_eval(),
          evalMode: engine.eval_mode(),
        });
        break;
      }

      case "load_nnue": {
        cancelLoop();
        engine.load_nnue(new Uint8Array(msg.bytes));
        sendState({ notice: "Loaded custom NNUE weights." });
        break;
      }

      case "clear_nnue": {
        cancelLoop();
        engine.clear_nnue();
        sendState({ notice: "Switched to tapered PSQT fallback." });
        break;
      }

      case "set_hash": {
        cancelLoop();
        engine.set_hash_mb(msg.mb || 16);
        break;
      }

      case "go": {
        cancelLoop();
        const maxDepth = Number(msg.depth || 12);
        const timeMs = Number(msg.timeMs || 0);
        const nodeLimit = Number(msg.nodes || 0);
        const multiPv = Number(msg.multiPv || 1);
        engine.start_search(maxDepth, timeMs, nodeLimit, multiPv);
        searching = true;
        const token = searchToken;
        runSearchChunk(token, true);
        break;
      }

      case "stop": {
        cancelLoop();
        self.postMessage({ type: "stopped" });
        break;
      }

      default:
        break;
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
