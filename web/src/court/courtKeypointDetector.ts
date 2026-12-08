import {
  type CameraFrame,
  type CalibrationLandmark,
  type CourtKeypoint,
  type CourtKeypointObservation,
  LANDMARK_ORDER,
  LANDMARK_ORDER_FINGERPRINT,
  type PlanarVector,
  type Size,
} from "./types";

export const MODEL_PAD_VALUE = 114;
export const MODEL_CONTRACT_IDENTIFIER = "heatmap-v1";
export const CONTRACT_METADATA_KEY = "rallyiq.court.contract";
export const LANDMARKS_METADATA_KEY = "rallyiq.court.landmarks";

/**
 * Captures the square letterbox transform shared by preprocessing and heatmap decode.
 * Direct port of `CourtKeypointLetterboxGeometry` in `RallyIQ/Services/CourtKeypointDetector.swift`.
 */
export class CourtKeypointLetterboxGeometry {
  readonly sourceSize: Size;
  readonly modelInputSize: number;
  readonly scale: number;
  readonly scaledSize: Size;
  readonly paddingX: number;
  readonly paddingY: number;

  constructor(sourceSize: Size, modelInputSize: number) {
    this.sourceSize = sourceSize;
    this.modelInputSize = modelInputSize;
    const width = Math.max(sourceSize.width, 1);
    const height = Math.max(sourceSize.height, 1);
    this.scale = Math.min(modelInputSize / width, modelInputSize / height);
    this.scaledSize = { width: width * this.scale, height: height * this.scale };
    this.paddingX = (modelInputSize - this.scaledSize.width) / 2;
    this.paddingY = (modelInputSize - this.scaledSize.height) / 2;
  }

  /**
   * Maps a model-input-space point back to source-normalized coordinates, or null when the point
   * sits in the letterbox pad band (beyond ~2 model pixels of the content edge).
   */
  sourceNormalizedPoint(modelX: number, modelY: number): PlanarVector | null {
    const normalizedX =
      (modelX - this.paddingX) / this.scale / Math.max(this.sourceSize.width, 1);
    const normalizedY =
      (modelY - this.paddingY) / this.scale / Math.max(this.sourceSize.height, 1);
    const toleranceX = 2 / Math.max(this.scaledSize.width, 1);
    const toleranceY = 2 / Math.max(this.scaledSize.height, 1);
    if (
      normalizedX < -toleranceX ||
      normalizedX > 1 + toleranceX ||
      normalizedY < -toleranceY ||
      normalizedY > 1 + toleranceY
    ) {
      return null;
    }
    return {
      x: Math.min(Math.max(normalizedX, 0), 1),
      y: Math.min(Math.max(normalizedY, 0), 1),
    };
  }
}

/** Seam over the court-keypoint detector so `CourtCalibrator` can be unit-tested with a fake. */
export interface CourtKeypointDetecting {
  detect(frame: CameraFrame): Promise<CourtKeypointObservation | null>;
}

export type HeatmapDataType = "float32" | "float16" | "float64" | "other";

export interface HeatmapTensor {
  readonly shape: readonly number[];
  readonly dataType: HeatmapDataType;
  /**
   * Contiguous row-major buffer: Float32Array for float32, Float64Array for float64,
   * or Uint16Array of IEEE-754 binary16 bits for float16.
   */
  readonly data: Float32Array | Float64Array | Uint16Array | Int32Array;
  readonly strides?: readonly number[];
}

/** Convert an IEEE-754 binary16 bit pattern to a JavaScript number (double). */
export function float16ToNumber(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x03ff;
  if (exp === 0) {
    return frac === 0 ? sign * 0 : sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

/** Encode a finite JavaScript number to IEEE-754 binary16 bits (round-to-nearest-even). */
export function numberToFloat16(value: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = value;
  const x = u32[0]!;
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127;
  const mant = x & 0x7fffff;

  if (exp === 128) {
    return sign | 0x7c00 | (mant !== 0 ? 0x0200 : 0);
  }
  if (exp > 15) {
    return sign | 0x7c00;
  }
  if (exp < -14) {
    if (exp < -24) return sign;
    const m = mant | 0x800000;
    const shift = -14 - exp + 13;
    const half = 1 << (shift - 1);
    const rounded = (m + half - 1 + ((m >>> shift) & 1)) >>> shift;
    return sign | rounded;
  }
  const half = 0x1000;
  let biased = exp + 15;
  let frac = (mant + half - 1 + ((mant >>> 13) & 1)) >>> 13;
  if (frac === 0x0400) {
    frac = 0;
    biased += 1;
    if (biased >= 31) return sign | 0x7c00;
  }
  return sign | (biased << 10) | frac;
}

/** Pure square-input check, matching `VisionCourtKeypointDetector.validatedSquareInputSize`. */
export function validatedSquareInputSize(
  pixelsWide: number,
  pixelsHigh: number
): number | null {
  if (pixelsWide > 0 && pixelsWide === pixelsHigh) {
    return pixelsWide;
  }
  return null;
}

/** True only when both contract identifier and landmark order match exactly. */
export function isContractCompatible(
  contract: string | null | undefined,
  landmarks: string | null | undefined
): boolean {
  return contract === MODEL_CONTRACT_IDENTIFIER && landmarks === LANDMARK_ORDER_FINGERPRINT;
}

export function isContractCompatibleMetadata(
  metadata: Readonly<Record<string, string | undefined>>
): boolean {
  return isContractCompatible(
    metadata[CONTRACT_METADATA_KEY],
    metadata[LANDMARKS_METADATA_KEY]
  );
}

/**
 * Validates ONNX session input/output names, tensor shapes, and metadata contract.
 * Returns the validated square model input size, or null if anything disagrees with `heatmap-v1`.
 */
export function validateOnnxModelContract(params: {
  inputNames: readonly string[];
  outputNames: readonly string[];
  inputShape: readonly (number | string)[] | undefined;
  outputShape: readonly (number | string)[] | undefined;
  metadata?: Readonly<Record<string, string | undefined>>;
}): number | null {
  if (!params.inputNames.includes("image") || !params.outputNames.includes("heatmaps")) {
    return null;
  }
  const inShape = params.inputShape;
  const outShape = params.outputShape;
  if (!inShape || inShape.length !== 4 || !outShape || outShape.length !== 4) {
    return null;
  }
  const channelsIn = inShape[1];
  const inH = inShape[2];
  const inW = inShape[3];
  if (
    channelsIn !== 3 ||
    typeof inH !== "number" ||
    typeof inW !== "number"
  ) {
    return null;
  }
  const inputSide = validatedSquareInputSize(inW, inH);
  if (inputSide === null) return null;

  const channelsOut = outShape[1];
  const outH = outShape[2];
  const outW = outShape[3];
  if (
    channelsOut !== LANDMARK_ORDER.length ||
    typeof outH !== "number" ||
    typeof outW !== "number" ||
    outH !== outW ||
    outH <= 0 ||
    inputSide % outH !== 0
  ) {
    return null;
  }

  if (params.metadata !== undefined && !isContractCompatibleMetadata(params.metadata)) {
    return null;
  }

  return inputSide;
}

/**
 * Minimal zero-dependency protobuf reader for ONNX `ModelProto.metadata_props` (field 14).
 * Lets the browser check `rallyiq.court.contract` and `rallyiq.court.landmarks` embedded directly
 * in the `.onnx` binary, mirroring Core ML's creator-defined metadata check on iOS.
 */
export function parseOnnxMetadataProps(bytes: Uint8Array): Record<string, string> {
  const props: Record<string, string> = {};
  const decoder = new TextDecoder("utf-8");

  function readVarint(buf: Uint8Array, pos: number): [number, number] {
    let result = 0;
    let shift = 0;
    let p = pos;
    while (p < buf.length) {
      const b = buf[p++]!;
      // Use multiplication instead of bitwise shift past 28 bits so large sizes stay exact.
      result += (b & 0x7f) * Math.pow(2, shift);
      if ((b & 0x80) === 0) return [result, p];
      shift += 7;
      if (shift > 56) throw new Error("varint overflow");
    }
    throw new Error("truncated varint");
  }

  function skipField(buf: Uint8Array, pos: number, wireType: number): number {
    switch (wireType) {
      case 0: {
        const [, next] = readVarint(buf, pos);
        return next;
      }
      case 1:
        return pos + 8;
      case 2: {
        const [len, next] = readVarint(buf, pos);
        return next + len;
      }
      case 5:
        return pos + 4;
      default:
        throw new Error(`unsupported protobuf wire type ${wireType}`);
    }
  }

  function parseStringEntry(slice: Uint8Array): [string, string] | null {
    let p = 0;
    let key: string | null = null;
    let value: string | null = null;
    while (p < slice.length) {
      const [tag, afterTag] = readVarint(slice, p);
      const field = Math.floor(tag / 8);
      const wireType = tag & 7;
      if (wireType === 2 && (field === 1 || field === 2)) {
        const [len, start] = readVarint(slice, afterTag);
        const end = start + len;
        if (end > slice.length) return null;
        const text = decoder.decode(slice.subarray(start, end));
        if (field === 1) key = text;
        else value = text;
        p = end;
      } else {
        p = skipField(slice, afterTag, wireType);
      }
    }
    return key !== null && value !== null ? [key, value] : null;
  }

  let pos = 0;
  try {
    while (pos < bytes.length) {
      const [tag, afterTag] = readVarint(bytes, pos);
      const field = Math.floor(tag / 8);
      const wireType = tag & 7;
      if (field === 14 && wireType === 2) {
        const [len, start] = readVarint(bytes, afterTag);
        const end = start + len;
        if (end > bytes.length) break;
        const entry = parseStringEntry(bytes.subarray(start, end));
        if (entry) props[entry[0]] = entry[1];
        pos = end;
      } else {
        pos = skipField(bytes, afterTag, wireType);
      }
    }
  } catch {
    return {};
  }
  return props;
}

/**
 * Decodes a `[1, 10, S, S]` (or `[10, S, S]`) probability heatmap tensor, one channel per
 * landmark in `LANDMARK_ORDER`.
 * Direct port of `VisionCourtKeypointDetector.decodeHeatmaps` in
 * `RallyIQ/Services/CourtKeypointDetector.swift`.
 */
export function decodeHeatmaps(
  tensor: HeatmapTensor,
  minimumConfidence: number,
  modelInputSize: number,
  letterboxGeometry: CourtKeypointLetterboxGeometry | null = null
): CourtKeypointObservation | null {
  const { shape, dataType, data } = tensor;
  if (!(shape.length === 3 || (shape.length === 4 && shape[0] === 1))) {
    return null;
  }
  const offset = shape.length - 3;
  const channels = shape[offset]!;
  const height = shape[offset + 1]!;
  const width = shape[offset + 2]!;
  const inputSide = Math.trunc(modelInputSize);
  if (
    channels !== LANDMARK_ORDER.length ||
    height !== width ||
    height <= 0 ||
    inputSide <= 0 ||
    inputSide % height !== 0
  ) {
    return null;
  }

  const cells = height;
  const cellStride = inputSide / cells;

  let channelStride: number;
  let rowStride: number;
  let colStride: number;
  if (tensor.strides && tensor.strides.length === shape.length) {
    channelStride = tensor.strides[offset]!;
    rowStride = tensor.strides[offset + 1]!;
    colStride = tensor.strides[offset + 2]!;
  } else {
    colStride = 1;
    rowStride = width;
    channelStride = height * width;
  }

  let valueAt: (c: number, r: number, col: number) => number;
  if (dataType === "float32" && data instanceof Float32Array) {
    valueAt = (c, r, col) => data[c * channelStride + r * rowStride + col * colStride]!;
  } else if (dataType === "float64" && data instanceof Float64Array) {
    valueAt = (c, r, col) => data[c * channelStride + r * rowStride + col * colStride]!;
  } else if (dataType === "float16" && data instanceof Uint16Array) {
    valueAt = (c, r, col) =>
      float16ToNumber(data[c * channelStride + r * rowStride + col * colStride]!);
  } else {
    return null;
  }

  const refine = (left: number, centre: number, right: number): number => {
    const l = Math.log(Math.max(left, 1e-6));
    const c = Math.log(Math.max(centre, 1e-6));
    const r = Math.log(Math.max(right, 1e-6));
    const curvature = l - 2 * c + r;
    if (!(curvature < -1e-9)) return 0;
    return Math.min(Math.max((0.5 * (l - r)) / curvature, -1), 1);
  };

  const keypoints: Partial<Record<CalibrationLandmark, CourtKeypoint>> = {};
  let count = 0;

  for (let channel = 0; channel < LANDMARK_ORDER.length; channel++) {
    const landmark = LANDMARK_ORDER[channel]!;
    let peak = -Infinity;
    let peakRow = 0;
    let peakCol = 0;
    for (let row = 0; row < cells; row++) {
      for (let col = 0; col < cells; col++) {
        const candidate = valueAt(channel, row, col);
        if (candidate > peak) {
          peak = candidate;
          peakRow = row;
          peakCol = col;
        }
      }
    }
    if (peak < minimumConfidence) continue;

    let u = peakCol;
    let v = peakRow;
    if (peakCol > 0 && peakCol < cells - 1) {
      u += refine(
        valueAt(channel, peakRow, peakCol - 1),
        peak,
        valueAt(channel, peakRow, peakCol + 1)
      );
    }
    if (peakRow > 0 && peakRow < cells - 1) {
      v += refine(
        valueAt(channel, peakRow - 1, peakCol),
        peak,
        valueAt(channel, peakRow + 1, peakCol)
      );
    }

    const modelX = (u + 0.5) * cellStride;
    const modelY = (v + 0.5) * cellStride;

    let position: PlanarVector;
    if (letterboxGeometry) {
      const unmapped = letterboxGeometry.sourceNormalizedPoint(modelX, modelY);
      if (!unmapped) continue;
      position = unmapped;
    } else {
      position = {
        x: Math.min(Math.max(modelX / modelInputSize, 0), 1),
        y: Math.min(Math.max(modelY / modelInputSize, 0), 1),
      };
    }

    keypoints[landmark] = { position, confidence: peak };
    count++;
  }

  return count === 0 ? null : { keypoints };
}

/**
 * Letterboxes an upright RGB or RGBA frame into a square `modelInputSize x modelInputSize`
 * uint8 HWC RGB buffer padded with `MODEL_PAD_VALUE` (114).
 *
 * Uses exact separable area-averaging when downscaling so thin court lines (e.g. 2 px at 1080p)
 * are averaged into the model pixel rather than skipped, matching `letterbox_bytes` (Pillow)
 * and `CILanczosScaleTransform` on iOS.
 */
export function letterboxToRgbUint8HWC(
  pixels: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  channels: 3 | 4,
  modelInputSize: number
): { rgb: Uint8Array; geometry: CourtKeypointLetterboxGeometry } {
  const size = Math.trunc(modelInputSize);
  const geometry = new CourtKeypointLetterboxGeometry({ width, height }, size);
  const dstW = Math.max(1, Math.round(geometry.scaledSize.width));
  const dstH = Math.max(1, Math.round(geometry.scaledSize.height));
  const padX = Math.round(geometry.paddingX);
  const padY = Math.round(geometry.paddingY);

  const out = new Uint8Array(size * size * 3);
  out.fill(MODEL_PAD_VALUE);

  // Horizontal pass: width -> dstW for every source row.
  const horiz = new Float32Array(height * dstW * 3);
  if (dstW <= width) {
    const srcPerDstX = width / dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const xStart = dx * srcPerDstX;
      const xEnd = (dx + 1) * srcPerDstX;
      const x0 = Math.floor(xStart);
      const x1 = Math.min(width - 1, Math.ceil(xEnd) - 1);
      const invLen = 1 / (xEnd - xStart);

      for (let sy = 0; sy < height; sy++) {
        let r = 0;
        let g = 0;
        let b = 0;
        const rowBase = sy * width * channels;
        for (let sx = x0; sx <= x1; sx++) {
          const w = Math.min(sx + 1, xEnd) - Math.max(sx, xStart);
          const idx = rowBase + sx * channels;
          r += pixels[idx]! * w;
          g += pixels[idx + 1]! * w;
          b += pixels[idx + 2]! * w;
        }
        const hIdx = (sy * dstW + dx) * 3;
        horiz[hIdx] = r * invLen;
        horiz[hIdx + 1] = g * invLen;
        horiz[hIdx + 2] = b * invLen;
      }
    }
  } else {
    // Bilinear upscale along X.
    for (let dx = 0; dx < dstW; dx++) {
      const sxF = ((dx + 0.5) * width) / dstW - 0.5;
      const sx0 = Math.max(0, Math.min(width - 1, Math.floor(sxF)));
      const sx1 = Math.max(0, Math.min(width - 1, sx0 + 1));
      const fx = Math.max(0, Math.min(1, sxF - sx0));
      const w0 = 1 - fx;
      for (let sy = 0; sy < height; sy++) {
        const rowBase = sy * width * channels;
        const i0 = rowBase + sx0 * channels;
        const i1 = rowBase + sx1 * channels;
        const hIdx = (sy * dstW + dx) * 3;
        horiz[hIdx] = pixels[i0]! * w0 + pixels[i1]! * fx;
        horiz[hIdx + 1] = pixels[i0 + 1]! * w0 + pixels[i1 + 1]! * fx;
        horiz[hIdx + 2] = pixels[i0 + 2]! * w0 + pixels[i1 + 2]! * fx;
      }
    }
  }

  // Vertical pass: height -> dstH, writing into the padded canvas.
  if (dstH <= height) {
    const srcPerDstY = height / dstH;
    for (let dy = 0; dy < dstH; dy++) {
      const yStart = dy * srcPerDstY;
      const yEnd = (dy + 1) * srcPerDstY;
      const y0 = Math.floor(yStart);
      const y1 = Math.min(height - 1, Math.ceil(yEnd) - 1);
      const invLen = 1 / (yEnd - yStart);
      const outRowBase = ((padY + dy) * size + padX) * 3;

      for (let dx = 0; dx < dstW; dx++) {
        let r = 0;
        let g = 0;
        let b = 0;
        for (let sy = y0; sy <= y1; sy++) {
          const w = Math.min(sy + 1, yEnd) - Math.max(sy, yStart);
          const hIdx = (sy * dstW + dx) * 3;
          r += horiz[hIdx]! * w;
          g += horiz[hIdx + 1]! * w;
          b += horiz[hIdx + 2]! * w;
        }
        const oIdx = outRowBase + dx * 3;
        out[oIdx] = Math.round(r * invLen);
        out[oIdx + 1] = Math.round(g * invLen);
        out[oIdx + 2] = Math.round(b * invLen);
      }
    }
  } else {
    // Bilinear upscale along Y.
    for (let dy = 0; dy < dstH; dy++) {
      const syF = ((dy + 0.5) * height) / dstH - 0.5;
      const sy0 = Math.max(0, Math.min(height - 1, Math.floor(syF)));
      const sy1 = Math.max(0, Math.min(height - 1, sy0 + 1));
      const fy = Math.max(0, Math.min(1, syF - sy0));
      const w0 = 1 - fy;
      const outRowBase = ((padY + dy) * size + padX) * 3;

      for (let dx = 0; dx < dstW; dx++) {
        const i0 = (sy0 * dstW + dx) * 3;
        const i1 = (sy1 * dstW + dx) * 3;
        const oIdx = outRowBase + dx * 3;
        out[oIdx] = Math.round(horiz[i0]! * w0 + horiz[i1]! * fy);
        out[oIdx + 1] = Math.round(horiz[i0 + 1]! * w0 + horiz[i1 + 1]! * fy);
        out[oIdx + 2] = Math.round(horiz[i0 + 2]! * w0 + horiz[i1 + 2]! * fy);
      }
    }
  }

  return { rgb: out, geometry };
}

/**
 * Letterboxes an upright RGB or RGBA frame into a Float32Array CHW `[1, 3, S, S]` tensor
 * in `0...1`, padded with `MODEL_PAD_VALUE / 255`.
 */
export function letterboxToFloat32CHW(
  pixels: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  channels: 3 | 4,
  modelInputSize: number
): { tensor: Float32Array; geometry: CourtKeypointLetterboxGeometry } {
  const { rgb, geometry } = letterboxToRgbUint8HWC(
    pixels,
    width,
    height,
    channels,
    modelInputSize
  );
  const size = Math.trunc(modelInputSize);
  const planeSize = size * size;
  const tensor = new Float32Array(3 * planeSize);
  const inv255 = 1 / 255;
  for (let i = 0; i < planeSize; i++) {
    const p = i * 3;
    tensor[i] = rgb[p]! * inv255;
    tensor[planeSize + i] = rgb[p + 1]! * inv255;
    tensor[2 * planeSize + i] = rgb[p + 2]! * inv255;
  }
  return { tensor, geometry };
}
