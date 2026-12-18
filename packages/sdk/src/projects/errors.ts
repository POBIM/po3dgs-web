// SPDX-License-Identifier: MIT

/**
 * Why a project could not be saved or opened, for the app to put into words:
 * - `quota`: the browser has no room left; `needed` and `free` say how much, in bytes
 * - `unsupported`: this browser, or its private mode, has no storage for projects
 * - `missing`: the project is not there any more, for example deleted in another tab
 * - `damaged`: a file of the project is incomplete
 */
export type ProjectStorageErrorCode = "quota" | "unsupported" | "missing" | "damaged";

export class ProjectStorageError extends Error {
  readonly code: ProjectStorageErrorCode;
  /** Bytes this save takes, when there was no room. */
  readonly needed?: number;
  /** Bytes that were left, when there was no room. */
  readonly free?: number;

  constructor(code: ProjectStorageErrorCode, message: string, room?: { needed: number; free: number }) {
    super(message);
    this.name = "ProjectStorageError";
    this.code = code;
    this.needed = room?.needed;
    this.free = room?.free;
  }
}
