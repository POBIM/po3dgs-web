// SPDX-License-Identifier: MIT
/** Draw a decoded frame upright, filling the canvas. */
export function drawUpright(ctx: OffscreenCanvasRenderingContext2D, frame: VideoFrame, rotation: number): void {
  const { width, height } = ctx.canvas;
  const sideways = rotation % 180 !== 0;
  const w = sideways ? height : width;
  const h = sideways ? width : height;
  ctx.setTransform(1, 0, 0, 1, width / 2, height / 2);
  ctx.rotate((rotation * Math.PI) / 180);
  ctx.drawImage(frame, -w / 2, -h / 2, w, h);
}
