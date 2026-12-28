// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap (POMap/scripts/build_loma_coreml_program.py).
/// <reference types="@webgpu/types" />
import type { Map2, Program } from "./net";
import { BESIDE, productGroups, ROWS, SET, tokenAt } from "./shaders";
import { type Attention, attention, ATTENTION_ROWS, GELU, layerNorm, linear, NORM_ROWS } from "./vit";

const { ceil, max } = Math;

/** Some of the tokens that a layer makes: all of them see their own keys, or what the options say. */
export interface Attending {
  options?: Partial<Attention>;
  /** What `options.extra` declares, from binding 2 on. */
  bindings?: GPUBindingResource[];
  /** Tokens and heads of the pass; all, if not given. */
  tokens?: number;
  heads?: number;
}

/** The layers of a DINOv2 transformer over `rows` tokens of `width` numbers, and the memory they need. */
export class Transformer {
  /** The tokens, one row each. */
  readonly tokens: Map2;
  /** Room for as many rows: the tokens after a norm, and what a layer adds. */
  readonly normed: Map2;
  readonly added: Map2;
  /** Three and four times as much: queries, keys and values, and the middle of the second half of a layer. */
  readonly heads: Map2;
  readonly wide: Map2;
  /** Tokens that each set of `heads` has room for: those whose queries and keys lie side by side are always together. */
  readonly room: number;

  constructor(
    private readonly p: Program,
    readonly rows: number,
    readonly width: number,
    readonly count: number
  ) {
    const groups = width / 4;
    this.room = p.tile.woven ? ceil(rows / BESIDE) * BESIDE : rows;
    this.tokens = p.map(rows + ROWS, 1, groups);
    [this.normed, this.heads, this.added, this.wide] = [1, 3, 1, 4].map((times) => p.map(max(rows + ROWS, this.room), times, groups));
  }

  free() {
    this.p.free(this.tokens, this.normed, this.heads, this.added, this.wide);
  }

  /** Puts the tokens after the norm `name` into `normed`. */
  norm(name: string) {
    const { p, rows, width, tokens, normed } = this;
    p.add("norm", layerNorm(rows, width / 4, 1e-6), [tokens, p.weight(`${name}.s`), p.weight(`${name}.b`), normed], rows / NORM_ROWS, 1);
  }

  /** One layer; `turn` may add passes that change the queries and keys. `cut` is called where the work may be cut into pieces. */
  layer(name: string, attend: Attending[] = [{}], turn?: () => void, cut?: () => void) {
    const { p, rows, width, count, room, tokens, normed, heads, added, wide } = this;
    const half = width / 4;
    // Weights of 4 bits have to be unpacked, so as many rows as possible make use of that.
    const tile = p.tile.wide ? p.tile : { ...p.tile, rows: 16, columns: 1 };
    const matrix = (part: string) => [p.weight(`${name}.${part}.w`), p.weight(`${name}.${part}.s`), p.weight(`${name}.${part}.b`)];
    const product = (groups: number) => productGroups(groups, rows, tile);
    const residual = { at: `row * ${half}u + col`, value: "old + v * half(gamma[col])", extra: "@group(0) @binding(5) var<storage, read> gamma: array<vec2u>;" };
    const [part, plain] = [`col % ${SET}u / 2u`, { ...tile, woven: false }];
    const matched = tile.woven ? `select(${tokenAt("row", part, plain)}, ${tokenAt("row", part, tile)}, col < ${2 * count * SET}u)` : tokenAt("row", part, plain);

    this.norm(`${name}.norm1`);
    p.add("qkv", linear(rows, width, tile, { at: `2u * (col / ${SET}u * ${(room * SET) / 2}u + ${matched}) + col % 2u`, value: "v" }), [normed, ...matrix("qkv"), heads], ...product(3 * half));
    turn?.();
    for (const { options, bindings = [], ...some } of attend) {
      p.add("attention", attention({ tokens: rows, room, heads: count, ...options }, p.tile), [heads, added, ...bindings], (some.tokens ?? rows) / ATTENTION_ROWS, some.heads ?? count);
      cut?.();
    }
    p.add("proj", linear(rows, width, tile, residual), [added, ...matrix("proj"), tokens, p.weight(`${name}.ls1`)], ...product(half));
    this.norm(`${name}.norm2`);
    p.add("fc1", linear(rows, width, tile, { at: `row * ${4 * half}u + col`, value: "gelu(v)", extra: GELU }), [normed, ...matrix("fc1"), wide], ...product(4 * half));
    p.add("fc2", linear(rows, 4 * width, tile, residual), [wide, ...matrix("fc2"), tokens, p.weight(`${name}.ls2`)], ...product(half));
  }
}
