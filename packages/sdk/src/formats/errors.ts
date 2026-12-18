// SPDX-License-Identifier: MIT

/**
 * Why a model file could not be read or written, for the app to put into words:
 * - `unknown`: not a model file of a kind we read
 * - `unsupported`: a known kind, in a variant we do not read
 * - `damaged`: cut short or inconsistent
 * - `empty`: no splats in it, or none left after the filter
 * - `too-large`: the scene does not fit the number range of the format, or memory ran out
 */
export type SplatFormatErrorCode = "unknown" | "unsupported" | "damaged" | "empty" | "too-large";

export class SplatFormatError extends Error {
  readonly code: SplatFormatErrorCode;

  constructor(code: SplatFormatErrorCode, message: string) {
    super(message);
    this.name = "SplatFormatError";
    this.code = code;
  }
}
