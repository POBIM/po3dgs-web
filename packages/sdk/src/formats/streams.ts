// SPDX-License-Identifier: MIT
/** Compressing and decompressing piece by piece, so that no model is ever unpacked twice in memory. */
import { SplatFormatError } from "./errors";
import type { Bytes } from "./ply";

export type Progress = (done: number) => void;

/** One array out of many. */
export function join(parts: Uint8Array[]): Bytes {
  const bytes = new Uint8Array(parts.reduce((n, part) => n + part.length, 0));
  let at = 0;
  for (const part of parts) {
    bytes.set(part, at);
    at += part.length;
  }
  return bytes;
}

/** Runs `write` with a sink whose input comes out compressed. */
export async function compress(
  format: CompressionFormat,
  write: (push: (bytes: Bytes) => Promise<void>) => Promise<void>
): Promise<Bytes> {
  const stream = new CompressionStream(format);
  const parts: Uint8Array[] = [];
  const collect = (async () => {
    const reader = stream.readable.getReader();
    for (let next = await reader.read(); !next.done; next = await reader.read()) parts.push(next.value);
  })();
  const writer = stream.writable.getWriter();
  // Waiting for each write keeps no more than one piece queued.
  await write((bytes) => writer.write(bytes));
  await writer.close();
  await collect;
  return join(parts);
}

export function decompress(source: ReadableStream<Bytes>, format: CompressionFormat): ReadableStream<Bytes> {
  return source.pipeThrough(new DecompressionStream(format) as ReadableWritablePair<Bytes, Bytes>);
}

/** Reads a stream in pieces of the caller's size. */
export class StreamReader {
  private readonly reader: ReadableStreamDefaultReader<Bytes>;
  private chunk: Uint8Array = new Uint8Array(0);
  private at = 0;

  constructor(stream: ReadableStream<Bytes>) {
    this.reader = stream.getReader();
  }

  private async more(): Promise<void> {
    let next;
    try {
      next = await this.reader.read();
    } catch {
      throw new SplatFormatError("damaged", "The compressed data is damaged");
    }
    if (next.done) throw new SplatFormatError("damaged", "The file ends too early");
    this.chunk = next.value;
    this.at = 0;
  }

  async read(size: number): Promise<Uint8Array> {
    const bytes = new Uint8Array(size);
    for (let filled = 0; filled < size; ) {
      if (this.at === this.chunk.length) await this.more();
      const part = this.chunk.subarray(this.at, this.at + size - filled);
      bytes.set(part, filled);
      filled += part.length;
      this.at += part.length;
    }
    return bytes;
  }

  /** Calls `take` with every one of `count` records of `width` bytes. */
  async records(count: number, width: number, take: (bytes: Uint8Array, at: number, record: number) => void): Promise<void> {
    for (let i = 0; i < count; ) {
      const whole = Math.min(count - i, Math.floor((this.chunk.length - this.at) / width));
      for (let k = 0; k < whole; k++) take(this.chunk, this.at + k * width, i + k);
      this.at += whole * width;
      i += whole;
      // The record that goes on in the next chunk.
      if (i < count) take(await this.read(width), 0, i++);
    }
  }

  cancel(): void {
    void this.reader.cancel().catch(() => undefined);
  }
}
