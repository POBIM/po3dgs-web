/** A text in Thai and English. `{0}`, `{1}`, ... are replaced by arguments. */
export type Entry = readonly [th: string, en: string];
export type Strings = Record<string, Entry>;
