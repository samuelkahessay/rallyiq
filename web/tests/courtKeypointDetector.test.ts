import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CONTRACT_METADATA_KEY,
  CourtKeypointLetterboxGeometry,
  type CourtKeypointObservation,
  decodeHeatmaps,
  type HeatmapDataType,
  type HeatmapTensor,
  isContractCompatible,
  isContractCompatibleMetadata,
  LANDMARK_ORDER,
  LANDMARK_ORDER_FINGERPRINT,
  LANDMARKS_METADATA_KEY,
  letterboxToRgbUint8HWC,
  MODEL_CONTRACT_IDENTIFIER,
  numberToFloat16,
  parseOnnxMetadataProps,
  validatedSquareInputSize,
  validateOnnxModelContract,
} from "../src/court";

interface Cell {
  channel: number;
  row: number;
  col: number;
  value: number;
}

const referenceCells: readonly Cell[] = [
  { channel: 0, row: 3, col: 4, value: 0.8 },
  { channel: 0, row: 3, col: 3, value: 0.2 },
  { channel: 0, row: 3, col: 5, value: 0.5 },
  { channel: 0, row: 2, col: 4, value: 0.4 },
  { channel: 0, row: 4, col: 4, value: 0.1 },
  { channel: 1, row: 0, col: 7, value: 0.9 },
  { channel: 1, row: 0, col: 6, value: 0.3 },
  { channel: 1, row: 1, col: 7, value: 0.6 },
  { channel: 2, row: 5, col: 2, value: 0.6 },
  { channel: 2, row: 5, col: 1, value: 0.3 },
  { channel: 2, row: 5, col: 3, value: 0.3 },
  { channel: 2, row: 4, col: 2, value: 0.05 },
  { channel: 2, row: 6, col: 2, value: 0.0 },
];

function makeHeatmaps(
  cells: readonly Cell[],
  shape: readonly number[] = [1, 10, 8, 8],
  dataType: HeatmapDataType = "float32"
): HeatmapTensor {
  const count = shape.reduce((a, b) => a * b, 1);
  const offset = shape.length - 3;
  const h = shape[offset + 1] ?? 1;
  const w = shape[offset + 2] ?? 1;

  if (dataType === "float16") {
    const data = new Uint16Array(count);
    for (const c of cells) {
      data[(c.channel * h + c.row) * w + c.col] = numberToFloat16(c.value);
    }
    return { shape, dataType, data };
  }
  if (dataType === "float64") {
    const data = new Float64Array(count);
    for (const c of cells) {
      data[(c.channel * h + c.row) * w + c.col] = c.value;
    }
    return { shape, dataType, data };
  }
  if (dataType === "other") {
    const data = new Int32Array(count);
    return { shape, dataType, data };
  }
  const data = new Float32Array(count);
  for (const c of cells) {
    data[(c.channel * h + c.row) * w + c.col] = c.value;
  }
  return { shape, dataType: "float32", data };
}

function decodeSmall(
  tensor: HeatmapTensor,
  minimumConfidence = 0.3,
  modelInputSize = 32
): CourtKeypointObservation | null {
  return decodeHeatmaps(tensor, minimumConfidence, modelInputSize);
}

function expectReferenceVectors(
  obs: CourtKeypointObservation | null,
  pixelAccuracy: number
) {
  expect(obs).not.toBeNull();
  expect(Object.keys(obs!.keypoints)).toHaveLength(3);
  const expected: ReadonlyArray<[number, number, number, number]> = [
    [0, 18.9872, 13.0, 0.8],
    [1, 30.0, 2.0, 0.9],
    [2, 10.0, 20.6295, 0.6],
  ];
  for (const [channel, x, y, confidence] of expected) {
    const keypoint = obs!.keypoints[LANDMARK_ORDER[channel]!];
    expect(keypoint).toBeDefined();
    expect(Math.abs(keypoint!.position.x * 32 - x)).toBeLessThanOrEqual(pixelAccuracy);
    expect(Math.abs(keypoint!.position.y * 32 - y)).toBeLessThanOrEqual(pixelAccuracy);
    expect(Math.abs(keypoint!.confidence - confidence)).toBeLessThanOrEqual(1e-3);
  }
}

describe("CourtKeypointDetector (ported from CourtKeypointDetectorTests.swift)", () => {
  it("decodes reference vectors from float32", () => {
    expectReferenceVectors(decodeSmall(makeHeatmaps(referenceCells)), 1e-3);
  });

  it("decodes reference vectors from float16", () => {
    expectReferenceVectors(
      decodeSmall(makeHeatmaps(referenceCells, [1, 10, 8, 8], "float16")),
      0.05
    );
  });

  it("decodes three-dimensional heatmaps", () => {
    expectReferenceVectors(
      decodeSmall(makeHeatmaps(referenceCells, [10, 8, 8])),
      1e-3
    );
  });

  it("rejects unsupported data type", () => {
    expect(
      decodeSmall(makeHeatmaps(referenceCells, [1, 10, 8, 8], "other"))
    ).toBeNull();
  });

  it("rejects wrong channel count", () => {
    expect(
      decodeSmall(makeHeatmaps([{ channel: 0, row: 3, col: 4, value: 0.8 }], [1, 9, 8, 8]))
    ).toBeNull();
    expect(
      decodeSmall(makeHeatmaps([{ channel: 0, row: 3, col: 4, value: 0.8 }], [1, 11, 8, 8]))
    ).toBeNull();
  });

  it("rejects non-square map", () => {
    expect(
      decodeSmall(makeHeatmaps([{ channel: 0, row: 3, col: 4, value: 0.8 }], [1, 10, 8, 6]))
    ).toBeNull();
  });

  it("rejects map size that does not divide input", () => {
    expect(
      decodeSmall(makeHeatmaps([{ channel: 0, row: 3, col: 4, value: 0.8 }], [1, 10, 7, 7]))
    ).toBeNull();
  });

  it("rejects wrong rank", () => {
    expect(
      decodeSmall({ shape: [1, 10], dataType: "float32", data: new Float32Array(10) })
    ).toBeNull();
  });

  it("drops landmarks below confidence", () => {
    const obs = decodeSmall(
      makeHeatmaps([
        { channel: 0, row: 3, col: 4, value: 0.8 },
        { channel: 1, row: 0, col: 7, value: 0.1 },
      ])
    );
    expect(Object.keys(obs?.keypoints ?? {})).toHaveLength(1);
    expect(obs?.keypoints[LANDMARK_ORDER[0]!]).toBeDefined();
    expect(obs?.keypoints[LANDMARK_ORDER[1]!]).toBeUndefined();
  });

  it("returns null when no landmark survives", () => {
    expect(
      decodeSmall(makeHeatmaps([{ channel: 0, row: 3, col: 4, value: 0.1 }]))
    ).toBeNull();
  });

  it("unmaps letterboxed peak to source-normalized point", () => {
    const geometry = new CourtKeypointLetterboxGeometry(
      { width: 1920, height: 1080 },
      480
    );
    const tensor = makeHeatmaps(
      [{ channel: 3, row: 76, col: 30, value: 0.9 }],
      [1, 10, 120, 120]
    );
    const obs = decodeHeatmaps(tensor, 0.3, 480, geometry);
    const kp = obs?.keypoints[LANDMARK_ORDER[3]!];
    expect(kp).toBeDefined();
    expect(Math.abs(kp!.position.x - 488 / 1920)).toBeLessThanOrEqual(1e-6);
    expect(Math.abs(kp!.position.y - 804 / 1080)).toBeLessThanOrEqual(1e-6);
  });

  it("drops peak in letterbox pad band", () => {
    const geometry = new CourtKeypointLetterboxGeometry(
      { width: 1920, height: 1080 },
      480
    );
    const tensor = makeHeatmaps(
      [
        { channel: 0, row: 12, col: 60, value: 0.9 },
        { channel: 1, row: 76, col: 30, value: 0.9 },
      ],
      [1, 10, 120, 120]
    );
    const obs = decodeHeatmaps(tensor, 0.3, 480, geometry);
    expect(obs?.keypoints[LANDMARK_ORDER[0]!]).toBeUndefined();
    expect(obs?.keypoints[LANDMARK_ORDER[1]!]).toBeDefined();
  });

  it("validatedSquareInputSize accepts square and rejects rest", () => {
    expect(validatedSquareInputSize(480, 480)).toBe(480);
    expect(validatedSquareInputSize(640, 640)).toBe(640);
    expect(validatedSquareInputSize(480, 640)).toBeNull();
    expect(validatedSquareInputSize(0, 0)).toBeNull();
  });

  it("metadata contract validation", () => {
    expect(
      isContractCompatible("heatmap-v1", LANDMARK_ORDER_FINGERPRINT)
    ).toBe(true);
    expect(isContractCompatible(null, null)).toBe(false);
    expect(isContractCompatible("heatmap-v1", null)).toBe(false);
    expect(isContractCompatible(null, LANDMARK_ORDER_FINGERPRINT)).toBe(false);
    expect(
      isContractCompatible("heatmap-v2", LANDMARK_ORDER_FINGERPRINT)
    ).toBe(false);
    const reversed = [...LANDMARK_ORDER].reverse().join(",");
    expect(isContractCompatible("heatmap-v1", reversed)).toBe(false);
    expect(
      isContractCompatibleMetadata({
        [CONTRACT_METADATA_KEY]: MODEL_CONTRACT_IDENTIFIER,
        [LANDMARKS_METADATA_KEY]: LANDMARK_ORDER_FINGERPRINT,
      })
    ).toBe(true);
    expect(isContractCompatibleMetadata({})).toBe(false);
  });

  it("pins frozen landmark order fingerprint", () => {
    expect(LANDMARK_ORDER_FINGERPRINT).toBe(
      "front_left,front_right,short_left_wall,short_left_outer,t_point," +
        "short_right_outer,short_right_wall,service_left_rear,service_center_rear,service_right_rear"
    );
  });

  it("validates ONNX model contract names, shapes, and metadata", () => {
    const validMeta = {
      [CONTRACT_METADATA_KEY]: MODEL_CONTRACT_IDENTIFIER,
      [LANDMARKS_METADATA_KEY]: LANDMARK_ORDER_FINGERPRINT,
    };
    expect(
      validateOnnxModelContract({
        inputNames: ["image"],
        outputNames: ["heatmaps"],
        inputShape: ["batch", 3, 480, 480],
        outputShape: ["batch", 10, 120, 120],
        metadata: validMeta,
      })
    ).toBe(480);

    expect(
      validateOnnxModelContract({
        inputNames: ["wrong"],
        outputNames: ["heatmaps"],
        inputShape: [1, 3, 480, 480],
        outputShape: [1, 10, 120, 120],
        metadata: validMeta,
      })
    ).toBeNull();

    expect(
      validateOnnxModelContract({
        inputNames: ["image"],
        outputNames: ["heatmaps"],
        inputShape: [1, 3, 480, 480],
        outputShape: [1, 9, 120, 120],
        metadata: validMeta,
      })
    ).toBeNull();

    expect(
      validateOnnxModelContract({
        inputNames: ["image"],
        outputNames: ["heatmaps"],
        inputShape: [1, 3, 480, 480],
        outputShape: [1, 10, 120, 120],
        metadata: {},
      })
    ).toBeNull();
  });

  it("model input keeps training grey pad (114) and exact picture bytes", () => {
    const width = 1920;
    const height = 1080;
    const rgb = new Uint8Array(width * height * 3);
    for (let i = 0; i < width * height; i++) {
      rgb[3 * i] = 200;
      rgb[3 * i + 1] = 40;
      rgb[3 * i + 2] = 40;
    }
    const { rgb: out } = letterboxToRgbUint8HWC(rgb, width, height, 3, 480);
    const pixel = (x: number, y: number) => {
      const idx = (y * 480 + x) * 3;
      return { r: out[idx]!, g: out[idx + 1]!, b: out[idx + 2]! };
    };
    const pad = pixel(240, 10);
    const pic = pixel(240, 240);
    expect(Math.abs(pad.r - 114)).toBeLessThanOrEqual(1);
    expect(Math.abs(pad.g - 114)).toBeLessThanOrEqual(1);
    expect(Math.abs(pad.b - 114)).toBeLessThanOrEqual(1);
    expect(Math.abs(pic.r - 200)).toBeLessThanOrEqual(1);
    expect(Math.abs(pic.g - 40)).toBeLessThanOrEqual(1);
    expect(Math.abs(pic.b - 40)).toBeLessThanOrEqual(1);
  });

  it("model input keeps a court line thinner than a model pixel", () => {
    const width = 1920;
    const height = 1080;
    const rgb = new Uint8Array(width * height * 3);
    for (let y = 0; y < height; y++) {
      for (const x of [963, 964]) {
        const idx = (y * width + x) * 3;
        rgb[idx] = 255;
        rgb[idx + 1] = 255;
        rgb[idx + 2] = 255;
      }
    }
    const { rgb: out } = letterboxToRgbUint8HWC(rgb, width, height, 3, 480);
    let brightest = 0;
    for (let x = 236; x <= 244; x++) {
      const red = out[(240 * 480 + x) * 3]!;
      if (red > brightest) brightest = red;
    }
    expect(brightest).toBeGreaterThan(40);
  });

  it("reads contract metadata directly from downloaded model.onnx when present", () => {
    const modelPath = path.resolve(__dirname, "../public/models/model.onnx");
    if (!fs.existsSync(modelPath)) {
      return;
    }
    const bytes = new Uint8Array(fs.readFileSync(modelPath));
    const props = parseOnnxMetadataProps(bytes);
    expect(props[CONTRACT_METADATA_KEY]).toBe(MODEL_CONTRACT_IDENTIFIER);
    expect(props[LANDMARKS_METADATA_KEY]).toBe(LANDMARK_ORDER_FINGERPRINT);
    expect(isContractCompatibleMetadata(props)).toBe(true);
  });
});
