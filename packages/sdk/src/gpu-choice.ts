// SPDX-License-Identifier: MIT
/**
 * Which graphics card the browser works with. Every part of the app asks for the fast one, but Chrome
 * and Edge on Windows ignore that and use the one of the browser itself, in laptops mostly the chip
 * inside the processor. Only the user can change it, so the app has to notice and tell how.
 */

/** Null when the name does not tell. */
export type GpuKind = "integrated" | "discrete" | "software" | null;

export function gpuKind(name: string): GpuKind {
  if (/swiftshader|llvmpipe|basic render/i.test(name)) return "software";
  if (/nvidia|geforce|quadro/i.test(name)) return "discrete";
  if (/intel/i.test(name)) return /\barc\b.*\b[ab]\d{2,3}m?\b/i.test(name) ? "discrete" : "integrated";
  if (/radeon/i.test(name)) {
    // "Radeon(TM) Graphics", "Radeon 780M", "RX Vega 11 Graphics"
    if (/radeon(\(tm\))? graphics|\b\d{3}m\b(?!.*\brx\b)|vega \d{1,2} (mobile )?graphics/i.test(name) && !/\brx \d{3,4}/i.test(name)) return "integrated";
    return /\b(rx|pro)\b/i.test(name) ? "discrete" : null;
  }
  return null;
}

/** The name of the card out of what WebGL tells, such as "ANGLE (Intel, Intel(R) UHD Graphics (0x9A60) Direct3D11 vs_5_0 ps_5_0, D3D11)". */
export function cardName(renderer: string): string {
  const inside = /^ANGLE \((.*)\)$/.exec(renderer)?.[1];
  const name = inside ? (inside.split(", ")[1] ?? inside) : renderer;
  return name.replace(/\s*(\(0x[0-9a-f]+\)|Direct3D.*|OpenGL.*|\/PCIe.*)/gi, "").replace(/^ANGLE Metal Renderer: /, "").trim();
}

/** WebGPU keeps the name of the card to itself; WebGL tells it. Null where it does not, or is of another maker. */
export function webGlCardName(vendor: string | undefined): string | null {
  if (typeof OffscreenCanvas === "undefined") return null;
  try {
    const gl = new OffscreenCanvas(1, 1).getContext("webgl2", { powerPreference: "high-performance" });
    const about = gl?.getExtension("WEBGL_debug_renderer_info");
    const name = gl && about ? cardName(String(gl.getParameter(about.UNMASKED_RENDERER_WEBGL))) : "";
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return name && vendor && name.toLowerCase().includes(vendor.toLowerCase()) ? name : null;
  } catch {
    return null;
  }
}

/** Where the user can make this browser use the fast card; null where asking for it is enough. */
export interface GpuSwitch {
  /** Address of the browser's own switch, which a page may not open. Null in browsers without one. */
  flag: string | null;
  /** The page of the Windows settings where each app gets its card. */
  windowsSettings: string;
}

export function gpuSwitch(userAgent: string): GpuSwitch | null {
  if (!/Windows NT/.test(userAgent)) return null;
  const browser = /\bEdg\//.test(userAgent) ? "edge" : /\bOPR\//.test(userAgent) ? "opera" : /\bChrome\//.test(userAgent) ? "chrome" : null;
  return { flag: browser && `${browser}://flags/#force-high-performance-gpu`, windowsSettings: "ms-settings:display-advancedgraphics" };
}
