// SPDX-License-Identifier: MIT
export type CameraProblem =
  /** Chosen as 360, but not 2:1. */
  | "not-360"
  /** 360 pictures of different sizes. */
  | "mixed-sizes"
  /** Named .osv, but without two square video tracks of one size. */
  | "not-osv"
  /** One of the two files that an Insta360 writes, one for each lens. */
  | "insv-pair"
  /** Named .insv, but not a video that can be read. */
  | "not-insv";

/** A file that cannot be used as the chosen kind. The message is English; a page translates `code`. */
export class CameraInputError extends Error {
  override readonly name = "CameraInputError";
  readonly code: CameraProblem;

  constructor(code: CameraProblem, message: string) {
    super(message);
    this.code = code;
  }
}
