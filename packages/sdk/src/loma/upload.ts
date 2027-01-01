// SPDX-License-Identifier: Apache-2.0
/// <reference types="@webgpu/types" />

/** STORAGE | COPY_DST */
const USAGE = 0x80 | 0x8;
/** The browser holds a copy of what is written until the GPU has it, so this much is written at once. */
const WRITTEN_BYTES = 16 << 20;

/** A part of a network's weights on the GPU. Once this is done, nothing of it is left in memory but `data`. */
export async function uploadPart(device: GPUDevice, data: Uint8Array<ArrayBuffer>): Promise<GPUBuffer> {
  const buffer = device.createBuffer({ size: data.length, usage: USAGE });
  for (let at = 0; at < data.length; at += WRITTEN_BYTES) {
    device.queue.writeBuffer(buffer, at, data, at, Math.min(WRITTEN_BYTES, data.length - at));
    await device.queue.onSubmittedWorkDone();
  }
  return buffer;
}
