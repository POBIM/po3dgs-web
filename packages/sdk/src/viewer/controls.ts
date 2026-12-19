// SPDX-License-Identifier: MIT

/** What the user does on the canvas, in CSS pixels from its corner. */
export interface ControlHandlers {
  /** A drag with the main button or one finger, or with any other button or Shift; now at `x`. */
  drag(dx: number, dy: number, how: "main" | "other" | "touch", x: number): void;
  /** Two fingers: how far they moved together, and by what factor they moved apart. */
  pinch(dx: number, dy: number, factor: number): void;
  /** Wheel or trackpad, in pixels of scrolling; positive towards the user. */
  scroll(amount: number, fast: boolean): void;
  click(x: number, y: number, how: { alt: boolean; touch: boolean }): void;
  doubleClick(x: number, y: number): void;
  /** The pointer moved with no button held. */
  hover(x: number, y: number): void;
  /** A key went down; true when it did something. */
  key(code: string, shift: boolean): boolean;
}

export interface Controls {
  /** Physical keys held down now; letters by their place, so that a Thai keyboard works too. */
  readonly held: ReadonlySet<string>;
  readonly shift: boolean;
  readonly dragging: boolean;
  detach(): void;
}

/** Keys that act for as long as they are held. */
export const HELD_KEYS = new Set([
  "KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
  "Equal", "Minus", "NumpadAdd", "NumpadSubtract",
]);
/** A press that moves less than this is a click. */
const CLICK_PIXELS = 5;
const LINE_PIXELS = 16;

export function attachControls(canvas: HTMLCanvasElement, on: ControlHandlers): Controls {
  const held = new Set<string>();
  const pointers = new Map<number, { x: number; y: number }>();
  let shift = false;
  let travelled = 0;
  let mostPointers = 0;
  let pinchScale = 1;
  const abort = new AbortController();
  const listen = <K extends keyof HTMLElementEventMap>(type: K, act: (event: HTMLElementEventMap[K]) => void) =>
    canvas.addEventListener(type, act, { signal: abort.signal, passive: false });
  const place = (e: MouseEvent) => {
    const box = canvas.getBoundingClientRect();
    return { x: e.clientX - box.left, y: e.clientY - box.top };
  };

  listen("pointerdown", (e) => {
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(e.pointerId);
    if (pointers.size === 0) travelled = mostPointers = 0;
    pointers.set(e.pointerId, place(e));
    mostPointers = Math.max(mostPointers, pointers.size);
  });
  listen("pointermove", (e) => {
    const before = pointers.get(e.pointerId);
    const now = place(e);
    if (!before) {
      if (e.pointerType !== "touch") on.hover(now.x, now.y);
      return;
    }
    const [dx, dy] = [now.x - before.x, now.y - before.y];
    travelled += Math.hypot(dx, dy);
    const others = [...pointers].filter(([id]) => id !== e.pointerId).map(([, p]) => p);
    pointers.set(e.pointerId, now);
    if (travelled < CLICK_PIXELS) return;
    if (others.length > 0) {
      const [other] = others;
      const apart = Math.hypot(now.x - other.x, now.y - other.y) / Math.max(1, Math.hypot(before.x - other.x, before.y - other.y));
      // Each finger reports its own moves, so each moves the middle by half.
      on.pinch(dx / 2, dy / 2, apart);
    } else if (e.pointerType === "touch") {
      // The finger left over from a pinch does not turn the view.
      if (mostPointers === 1) on.drag(dx, dy, "touch", now.x);
    } else on.drag(dx, dy, e.buttons & 1 && !e.shiftKey ? "main" : "other", now.x);
  });
  const release = (e: PointerEvent) => {
    if (!pointers.delete(e.pointerId) || pointers.size > 0) return;
    if (e.type === "pointerup" && e.button === 0 && mostPointers === 1 && travelled < CLICK_PIXELS) {
      const { x, y } = place(e);
      on.click(x, y, { alt: e.altKey, touch: e.pointerType === "touch" });
    }
  };
  listen("pointerup", release);
  listen("pointercancel", release);
  listen("lostpointercapture", (e) => pointers.delete(e.pointerId));
  listen("dblclick", (e) => {
    const { x, y } = place(e);
    on.doubleClick(x, y);
  });
  listen("contextmenu", (e) => e.preventDefault());

  listen("wheel", (e) => {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? LINE_PIXELS : e.deltaMode === 2 ? canvas.clientHeight : 1;
    // Shift turns the wheel sideways on some systems. A trackpad pinch arrives as small steps with Ctrl.
    const amount = (e.deltaY || (e.shiftKey ? e.deltaX : 0)) * unit * (e.ctrlKey ? 6 : 1);
    if (amount) on.scroll(Math.max(-240, Math.min(240, amount)), e.shiftKey);
  });
  // Safari reports a trackpad pinch with events of its own.
  for (const type of ["gesturestart", "gesturechange"]) {
    canvas.addEventListener(
      type,
      (e) => {
        e.preventDefault();
        const { scale } = e as unknown as { scale: number };
        if (pointers.size > 0) return;
        if (type === "gesturechange") on.pinch(0, 0, scale / pinchScale);
        pinchScale = type === "gesturestart" ? 1 : scale;
      },
      { signal: abort.signal, passive: false }
    );
  }

  listen("keydown", (e) => {
    shift = e.shiftKey;
    // Ctrl and Cmd belong to the browser and to the page.
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const acted = on.key(e.code, e.shiftKey);
    if (HELD_KEYS.has(e.code)) held.add(e.code);
    if (acted || HELD_KEYS.has(e.code)) e.preventDefault();
  });
  listen("keyup", (e) => {
    shift = e.shiftKey;
    // macOS does not report the release of a key while Cmd is down.
    if (e.key === "Meta") held.clear();
    held.delete(e.code);
  });
  listen("blur", () => held.clear());

  return {
    held,
    get shift() {
      return shift;
    },
    get dragging() {
      return pointers.size > 0;
    },
    detach: () => abort.abort(),
  };
}
