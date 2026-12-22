// SPDX-License-Identifier: MIT
import { openPhotoFile, type PhotoFile } from "../resources/room";

type Numbers = Float32Array<ArrayBuffer> | Int8Array<ArrayBuffer>;

/**
 * One array for each photo that is needed again much later, such as its descriptors: 6 MB a photo,
 * which was most of the memory that the search for cameras took. They wait in a file of the browser's
 * own storage; what that has no room for stays in memory.
 */
export class Shelf<T extends Numbers> {
  private readonly items: (T | { at: number; length: number })[] = [];
  /** The last ones read, in order of their use. */
  private readonly latest = new Map<number, T>();
  private end = 0;
  private file: PhotoFile | null;
  private readonly make: new (length: number) => T;
  private readonly keep: number;

  /** `keep` is how many of the arrays read last stay in memory. */
  constructor(file: PhotoFile | null, make: new (length: number) => T, keep: number) {
    this.file = file;
    this.make = make;
    this.keep = keep;
  }

  static async open<T extends Numbers>(make: new (length: number) => T, keep: number): Promise<Shelf<T>> {
    return new Shelf(await openPhotoFile(), make, keep);
  }

  get size(): number {
    return this.items.length;
  }

  add(array: T): void {
    const at = this.end;
    let written = 0;
    try {
      written = this.file?.write(array, { at }) ?? 0;
    } catch {
      // The storage is full.
    }
    if (!this.file || written < array.byteLength) this.items.push(array);
    else {
      this.items.push({ at, length: array.length });
      this.end += written;
    }
  }

  get(index: number): T {
    const item = this.items[index];
    if (ArrayBuffer.isView(item)) return item;
    let array = this.latest.get(index);
    if (array) this.latest.delete(index);
    else {
      array = new this.make(item.length);
      if (this.file?.read(array, { at: item.at }) !== array.byteLength) throw new Error("The browser lost the features of a photo.");
    }
    if (this.keep > 0) this.latest.set(index, array);
    if (this.latest.size > this.keep) this.latest.delete(this.latest.keys().next().value!);
    return array;
  }

  /** Forgets everything. The browser deletes the file later, so its content goes now. */
  clear(): void {
    this.items.length = this.end = 0;
    this.latest.clear();
    this.file?.truncate(0);
    this.file?.close();
    this.file = null;
  }
}
