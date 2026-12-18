import { useEffect, useRef, useState } from "react";
import { fitRect } from "./format";

export interface DecodedPhoto {
  bitmap: ImageBitmap;
  width: number;
  height: number;
  /** Natural dimensions of the original file, populated when decoded at full size. */
  naturalWidth?: number;
  naturalHeight?: number;
}

const MAX_THUMBS = 96;
const MAX_FULL = 16;
const THUMB_WIDTH = 280;
const MAX_CONCURRENT = 4;

type ReadyListener = () => void;

class BoundedBitmapCache {
  private entries = new Map<File, DecodedPhoto>();
  private pending = new Map<File, Promise<DecodedPhoto | null>>();
  private listeners = new Map<File, Set<ReadyListener>>();
  private queue: Array<() => void> = [];
  private active = 0;

  constructor(
    private readonly maxSize: number,
    private readonly resizeWidth: number | null
  ) {}

  peek(file: File | undefined): DecodedPhoto | null {
    if (!file) return null;
    const hit = this.entries.get(file);
    if (!hit) return null;
    // Refresh LRU order.
    this.entries.delete(file);
    this.entries.set(file, hit);
    return hit;
  }

  request(file: File | undefined, onReady: ReadyListener): () => void {
    if (!file) return () => {};
    if (this.entries.has(file)) return () => {};

    let set = this.listeners.get(file);
    if (!set) {
      set = new Set();
      this.listeners.set(file, set);
    }
    set.add(onReady);

    if (!this.pending.has(file)) {
      const task = this.enqueueDecode(file);
      this.pending.set(file, task);
      void task.then((decoded) => {
        this.pending.delete(file);
        if (decoded) {
          this.put(file, decoded);
        }
        const waiters = this.listeners.get(file);
        this.listeners.delete(file);
        if (waiters && decoded) {
          for (const fn of waiters) fn();
        }
      });
    }

    return () => {
      const cur = this.listeners.get(file);
      if (!cur) return;
      cur.delete(onReady);
      if (cur.size === 0) this.listeners.delete(file);
    };
  }

  clear(): void {
    for (const entry of this.entries.values()) {
      try {
        entry.bitmap.close();
      } catch {
        // Already closed.
      }
    }
    this.entries.clear();
    this.listeners.clear();
    this.queue.length = 0;
  }

  private put(file: File, photo: DecodedPhoto): void {
    const existing = this.entries.get(file);
    if (existing && existing !== photo) {
      try {
        existing.bitmap.close();
      } catch {
        // Ignore.
      }
    }
    this.entries.delete(file);
    this.entries.set(file, photo);
    while (this.entries.size > this.maxSize) {
      const oldestKey = this.entries.keys().next().value;
      if (!oldestKey) break;
      const oldest = this.entries.get(oldestKey);
      this.entries.delete(oldestKey);
      if (oldest) {
        try {
          oldest.bitmap.close();
        } catch {
          // Ignore.
        }
      }
    }
  }

  private enqueueDecode(file: File): Promise<DecodedPhoto | null> {
    return new Promise((resolve) => {
      const run = () => {
        this.active++;
        void this.decode(file)
          .then(resolve)
          .catch(() => resolve(null))
          .finally(() => {
            this.active--;
            const next = this.queue.shift();
            if (next) next();
          });
      };
      if (this.active < MAX_CONCURRENT) run();
      else this.queue.push(run);
    });
  }

  private async decode(file: File): Promise<DecodedPhoto | null> {
    if (typeof createImageBitmap !== "function") return null;
    try {
      if (this.resizeWidth) {
        const bitmap = await createImageBitmap(file, {
          resizeWidth: this.resizeWidth,
          resizeQuality: "medium",
        });
        return { bitmap, width: bitmap.width, height: bitmap.height };
      }
      const bitmap = await createImageBitmap(file);
      return {
        bitmap,
        width: bitmap.width,
        height: bitmap.height,
        naturalWidth: bitmap.width,
        naturalHeight: bitmap.height,
      };
    } catch {
      try {
        const bitmap = await createImageBitmap(file);
        return {
          bitmap,
          width: bitmap.width,
          height: bitmap.height,
          naturalWidth: bitmap.width,
          naturalHeight: bitmap.height,
        };
      } catch {
        return null;
      }
    }
  }
}

export const thumbCache = new BoundedBitmapCache(MAX_THUMBS, THUMB_WIDTH);
export const fullCache = new BoundedBitmapCache(MAX_FULL, null);

/** Clear and close cached bitmaps when a new job replaces the photo set. */
let lastPhotoSet: readonly File[] | null = null;
export function syncPhotoCache(photos: readonly File[]): void {
  if (lastPhotoSet !== null && lastPhotoSet !== photos) {
    thumbCache.clear();
    fullCache.clear();
  }
  lastPhotoSet = photos;
}

/** Read a decoded photo from either cache, triggering an async decode if absent. */
export function useDecodedPhoto(file: File | undefined, size: "thumb" | "full"): DecodedPhoto | null {
  const cache = size === "thumb" ? thumbCache : fullCache;
  const [, bump] = useState(0);

  useEffect(() => {
    if (!file || cache.peek(file)) return;
    return cache.request(file, () => bump((n) => n + 1));
  }, [cache, file]);

  return cache.peek(file);
}

/** Lightweight canvas thumbnail backed by the bounded `ImageBitmap` cache. */
export function ThumbCanvas({ file, alt }: { file: File | undefined; alt: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const photo = useDecodedPhoto(file, "thumb");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(40, Math.round(rect.width || canvas.clientWidth || 120));
    const cssH = Math.max(30, Math.round(rect.height || canvas.clientHeight || 80));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pxW = Math.round(cssW * dpr);
    const pxH = Math.round(cssH * dpr);
    if (canvas.width !== pxW || canvas.height !== pxH) {
      canvas.width = pxW;
      canvas.height = pxH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    if (!photo) return;
    try {
      const r = fitRect(photo.width, photo.height, { x: 0, y: 0, w: cssW, h: cssH });
      ctx.drawImage(photo.bitmap, r.x, r.y, r.w, r.h);
    } catch {
      // Bitmap may have been evicted right before paint.
    }
  }, [photo]);

  return (
    <canvas
      ref={canvasRef}
      className="process-media-canvas"
      role="img"
      aria-label={alt}
    />
  );
}
