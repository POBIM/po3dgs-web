/** Longest edge of a photo in the comparison, as in the desktop app: more than a screen shows. */
const EDGE = 2048;

async function decode(file: File): Promise<ImageBitmap> {
  const full = await createImageBitmap(file);
  const scale = EDGE / Math.max(full.width, full.height);
  if (scale >= 1) return full;
  const [resizeWidth, resizeHeight] = [full.width, full.height].map((v) => Math.round(v * scale));
  const small = await createImageBitmap(full, { resizeWidth, resizeHeight, resizeQuality: "high" });
  full.close();
  return small;
}

/** The decoded photos around the one that is shown, so that the next camera shows its photo at once. */
export class PhotoCache {
  private readonly images = new Map<File, Promise<ImageBitmap | null>>();

  /** The photo; null when it cannot be read. */
  get(file: File): Promise<ImageBitmap | null> {
    let image = this.images.get(file);
    if (!image) {
      image = decode(file).catch((err) => {
        console.warn(`The photo ${file.name} could not be read`, err);
        return null;
      });
      this.images.set(file, image);
    }
    return image;
  }

  /** Give back the memory of all other photos. */
  keep(files: File[]): void {
    for (const [file, image] of this.images) {
      if (files.includes(file)) continue;
      this.images.delete(file);
      void image.then((bitmap) => bitmap?.close());
    }
  }
}
