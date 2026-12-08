import type { CameraFrame, CourtLineImage } from "./types";

interface StoredFrame {
  readonly time: number;
  readonly pixels: Uint8Array;
}

/**
 * Copies of a few recent full-resolution camera frames, for the per-pixel median the line refiner
 * reads. Direct port of `RallyIQ/Services/CourtLineFrames.swift`.
 *
 * Keeps at most `capacity` copies spaced by at least `minimumSpacing` seconds, dropping the
 * interior copy whose neighbours are closest together so the median spans the whole warm-up
 * and moving Players vanish.
 */
export class CourtLineFrames {
  static readonly capacity = 6;
  static readonly minimumFrames = 5;
  static readonly minimumSpacing = 0.36;

  private frames: StoredFrame[] = [];
  private width = 0;
  private height = 0;

  get count(): number {
    return this.frames.length;
  }

  removeAll(): void {
    this.frames = [];
  }

  offer(frame: CameraFrame): void {
    const { width: frameWidth, height: frameHeight, time } = frame;
    if (frameWidth <= 0 || frameHeight <= 0) return;

    const last = this.frames[this.frames.length - 1];
    if (
      frameWidth !== this.width ||
      frameHeight !== this.height ||
      time < (last ? last.time : -Infinity)
    ) {
      this.frames = [];
      this.width = frameWidth;
      this.height = frameHeight;
    }

    const currentLast = this.frames[this.frames.length - 1];
    if (currentLast && time - currentLast.time < CourtLineFrames.minimumSpacing) {
      return;
    }

    const pixels = CourtLineFrames.extractRgb(frame);
    if (!pixels) return;

    this.frames.push({ time, pixels });
    if (this.frames.length > CourtLineFrames.capacity) {
      let closestIdx = 1;
      let closestSpan = Infinity;
      for (let i = 1; i < this.frames.length - 1; i++) {
        const span = this.frames[i + 1]!.time - this.frames[i - 1]!.time;
        if (span < closestSpan) {
          closestSpan = span;
          closestIdx = i;
        }
      }
      this.frames.splice(closestIdx, 1);
    }
  }

  /**
   * The per-pixel, per-channel median of the stored copies, or null with fewer than
   * `minimumFrames`. With an even count it is the mean of the two middle values, rounded up:
   * `(a + b + 1) >> 1`, matching Swift's `(a + b) / 2 + 0.5` truncated.
   */
  median(): CourtLineImage | null {
    const n = this.frames.length;
    if (n < CourtLineFrames.minimumFrames) return null;

    const byteCount = this.width * this.height * 3;
    const out = new Uint8Array(byteCount);

    if (n === 5) {
      const p0 = this.frames[0]!.pixels;
      const p1 = this.frames[1]!.pixels;
      const p2 = this.frames[2]!.pixels;
      const p3 = this.frames[3]!.pixels;
      const p4 = this.frames[4]!.pixels;
      for (let i = 0; i < byteCount; i++) {
        let a = p0[i]!;
        let b = p1[i]!;
        let c = p2[i]!;
        let d = p3[i]!;
        let e = p4[i]!;
        let t: number;
        // 9-comparator sorting network for 5 elements; median is c.
        if (a > b) { t = a; a = b; b = t; }
        if (d > e) { t = d; d = e; e = t; }
        if (a > c) { t = a; a = c; c = t; }
        if (b > c) { t = b; b = c; c = t; }
        if (a > d) { t = a; a = d; d = t; }
        if (c > d) { t = c; c = d; d = t; }
        if (b > e) { t = b; b = e; e = t; }
        if (b > c) { t = b; b = c; c = t; }
        if (c > d) { t = c; c = d; d = t; }
        out[i] = c;
      }
    } else if (n === 6) {
      const p0 = this.frames[0]!.pixels;
      const p1 = this.frames[1]!.pixels;
      const p2 = this.frames[2]!.pixels;
      const p3 = this.frames[3]!.pixels;
      const p4 = this.frames[4]!.pixels;
      const p5 = this.frames[5]!.pixels;
      for (let i = 0; i < byteCount; i++) {
        let a = p0[i]!;
        let b = p1[i]!;
        let c = p2[i]!;
        let d = p3[i]!;
        let e = p4[i]!;
        let f = p5[i]!;
        let t: number;
        // 12-comparator Bose-Nelson sorting network for 6 elements; middle two are c and d.
        if (a > b) { t = a; a = b; b = t; }
        if (c > d) { t = c; c = d; d = t; }
        if (e > f) { t = e; e = f; f = t; }
        if (a > c) { t = a; a = c; c = t; }
        if (b > d) { t = b; b = d; d = t; }
        if (a > e) { t = a; a = e; e = t; }
        if (c > e) { t = c; c = e; e = t; }
        if (b > f) { t = b; b = f; f = t; }
        if (d > f) { t = d; d = f; f = t; }
        if (b > c) { t = b; b = c; c = t; }
        if (d > e) { t = d; d = e; e = t; }
        if (c > d) { t = c; c = d; d = t; }
        out[i] = (c + d + 1) >> 1;
      }
    } else {
      const planes = this.frames.map((f) => f.pixels);
      const buf = new Uint8Array(n);
      const mid = n >> 1;
      const even = n % 2 === 0;
      for (let i = 0; i < byteCount; i++) {
        for (let k = 0; k < n; k++) buf[k] = planes[k]![i]!;
        buf.sort();
        out[i] = even ? (buf[mid - 1]! + buf[mid]! + 1) >> 1 : buf[mid]!;
      }
    }

    return { width: this.width, height: this.height, pixels: out };
  }

  private static extractRgb(frame: CameraFrame): Uint8Array | null {
    const pixelCount = frame.width * frame.height;
    if (frame.rgb) {
      if (frame.rgb.length < pixelCount * 3) return null;
      return new Uint8Array(frame.rgb.subarray(0, pixelCount * 3));
    }
    if (frame.rgba) {
      if (frame.rgba.length < pixelCount * 4) return null;
      const rgb = new Uint8Array(pixelCount * 3);
      const rgba = frame.rgba;
      for (let i = 0, j = 0; i < pixelCount * 4; i += 4, j += 3) {
        rgb[j] = rgba[i]!;
        rgb[j + 1] = rgba[i + 1]!;
        rgb[j + 2] = rgba[i + 2]!;
      }
      return rgb;
    }
    return null;
  }
}
