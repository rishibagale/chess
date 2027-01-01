/* tslint:disable */
/* eslint-disable */

export class Engine {
    free(): void;
    [Symbol.dispose](): void;
    clear_nnue(): void;
    eval_mode(): string;
    game_status(): string;
    /**
     * Returns static evaluation in centipawns from White's perspective.
     */
    get_eval(): number;
    get_fen(): string;
    in_check(): boolean;
    legal_moves(): any[];
    load_nnue(bytes: Uint8Array | number[]): void;
    make_move_uci(uci: string): boolean;
    constructor();
    search_step(budget_nodes: number): any;
    set_fen(fen: string): void;
    set_hash_mb(mb: number): void;
    side_to_move(): string;
    start_search(max_depth: number, time_ms: number, node_limit: number, multi_pv: number): void;
    stop_search(): void;
    undo_move(): boolean;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_engine_free: (a: number, b: number) => void;
    readonly engine_clear_nnue: (a: number) => void;
    readonly engine_eval_mode: (a: number) => [number, number];
    readonly engine_game_status: (a: number) => [number, number];
    readonly engine_get_eval: (a: number) => number;
    readonly engine_get_fen: (a: number) => [number, number];
    readonly engine_in_check: (a: number) => number;
    readonly engine_legal_moves: (a: number) => [number, number];
    readonly engine_load_nnue: (a: number, b: number, c: number) => [number, number];
    readonly engine_make_move_uci: (a: number, b: number, c: number) => [number, number, number];
    readonly engine_new: () => number;
    readonly engine_search_step: (a: number, b: number) => any;
    readonly engine_set_fen: (a: number, b: number, c: number) => [number, number];
    readonly engine_set_hash_mb: (a: number, b: number) => void;
    readonly engine_side_to_move: (a: number) => [number, number];
    readonly engine_start_search: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly engine_stop_search: (a: number) => void;
    readonly engine_undo_move: (a: number) => number;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_drop_slice: (a: number, b: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
