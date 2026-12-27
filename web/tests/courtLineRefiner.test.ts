import { describe, expect, it } from "vitest";
import {
  ALL_LANDMARKS,
  type CalibrationLandmark,
  type CameraFrame,
  CourtHomography,
  CourtHomographySolver,
  CourtLineFeature,
  CourtLineFrames,
  type CourtLineImage,
  CourtLineRefiner,
  SquashCourtGeometry,
  type Vec2,
  type Vec3,
} from "../src/court";

const SIZE = { width: 1280, height: 720 };

const LANDMARKS_PX: Record<CalibrationLandmark, Vec2> = {
  front_left: { x: 371.4, y: 403.1 },
  front_right: { x: 909.7, y: 412.3 },
  short_left_wall: { x: 170.7, y: 505.8 },
  short_left_outer: { x: 415.8, y: 509.7 },
  t_point: { x: 652.1, y: 513.5 },
  short_right_outer: { x: 887.3, y: 517.3 },
  short_right_wall: { x: 1128.8, y: 521.1 },
  service_left_rear: { x: 350.4, y: 583.1 },
  service_center_rear: { x: 659.8, y: 587.8 },
  service_right_rear: { x: 967.2, y: 592.5 },
};

const WOOD: Vec3 = { x: 205, y: 180, z: 140 };
const RED: Vec3 = { x: 170, y: 45, z: 45 };
const BLUE: Vec3 = { x: 60, y: 95, z: 150 };
const WHITE: Vec3 = { x: 245, y: 245, z: 245 };
const WALL: Vec3 = { x: 235, y: 235, z: 230 };

function uniform(seed: bigint): () => number {
  const mask = (1n << 64n) - 1n;
  let state = ((seed * 0x9e3779b97f4a7c15n) & mask) | 1n;
  return () => {
    state = (state * 6364136223846793005n + 1442695040888963407n) & mask;
    return Number(state >> 11n) / 9007199254740992;
  };
}

function gaussian(seed: bigint): () => number {
  const rand = uniform(seed);
  return () => {
    const u = Math.max(rand(), 1e-12);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
}

function fitLandmarks(landmarks: Record<CalibrationLandmark, Vec2>): CourtHomography {
  const court: Vec2[] = [];
  const pixel: Vec2[] = [];
  for (const landmark of ALL_LANDMARKS) {
    court.push(SquashCourtGeometry.courtMeters(landmark)!);
    pixel.push(landmarks[landmark]);
  }
  return new CourtHomography(CourtHomographySolver.solve(court, pixel)!);
}

function trueHomography(): CourtHomography {
  return fitLandmarks(LANDMARKS_PX);
}

function perturbedHomography(seed: bigint, pixels = 4): CourtHomography {
  const rand = uniform(seed);
  const perturbed = {} as Record<CalibrationLandmark, Vec2>;
  for (const landmark of ALL_LANDMARKS) {
    const pt = LANDMARKS_PX[landmark];
    perturbed[landmark] = {
      x: pt.x + pixels * (2 * rand() - 1),
      y: pt.y + pixels * (2 * rand() - 1),
    };
  }
  return fitLandmarks(perturbed);
}

function worstLineGapPx(a: CourtHomography, b: CourtHomography): number {
  let worst = 0;
  for (const line of CourtLineFeature.painted) {
    for (let i = 0; i < 50; i++) {
      const m = line.courtPoint(line.start + ((line.end - line.start) * i) / 49);
      const pa = a.pixel(m);
      const pb = b.pixel(m);
      if (pb.x < 0 || pb.x >= SIZE.width || pb.y < 0 || pb.y >= SIZE.height) continue;
      worst = Math.max(worst, Math.hypot(pa.x - pb.x, pa.y - pb.y));
    }
  }
  return worst;
}

function renderCourt(
  homography: CourtHomography,
  options: {
    floor?: Vec3;
    paint?: Vec3;
    walls?: boolean;
    occluders?: ReadonlyArray<readonly [number, number, number, number]>;
    hideFromRow?: number;
  } = {}
): CourtLineImage {
  const floor = options.floor ?? WOOD;
  const paint = options.paint ?? RED;
  const walls = options.walls ?? true;
  const occluders = options.occluders ?? [];
  const hideFromRow = options.hideFromRow;

  const { width, height } = SIZE;
  const g = homography.pixelToCourt.m;
  const courtWidth = SquashCourtGeometry.courtWidthM;
  const half = SquashCourtGeometry.lineWidthM / 2;

  const junctionLines = walls
    ? CourtLineFeature.junctions.map((junction) => {
        const image = homography.pixelToCourt.leftMultiply(junction.courtLine);
        const norm = Math.hypot(image.x, image.y);
        return {
          lx: image.x,
          ly: image.y,
          lz: image.z,
          invNorm: 1 / norm,
          axis: junction.axis,
          start: junction.start,
          end: junction.end,
        };
      })
    : [];

  const halfFloor: Vec3 = { x: 0.5 * floor.x, y: 0.5 * floor.y, z: 0.5 * floor.z };

  const colour = (u: number, v: number): Vec3 => {
    const w = g[6] * u + g[7] * v + g[8];
    const x = (g[0] * u + g[1] * v + g[2]) / w;
    const y = (g[3] * u + g[4] * v + g[5]) / w;
    for (const j of junctionLines) {
      const pxDist = Math.abs(j.lx * u + j.ly * v + j.lz) * j.invNorm;
      const along = j.axis === "x" ? y : x;
      if (w > 0 && pxDist <= 1 && along >= j.start - 0.1 && along <= j.end + 0.1) {
        return halfFloor;
      }
    }
    const onFloor = walls ? w > 0 && x >= 0 && x <= courtWidth && y >= 0 : true;
    if (!onFloor) return WALL;
    for (const line of CourtLineFeature.painted) {
      const across = line.axis === "x" ? x : y;
      const along = line.axis === "x" ? y : x;
      if (
        Math.abs(across - line.value) <= half &&
        along >= line.start - half &&
        along <= line.end + half
      ) {
        return paint;
      }
    }
    return floor;
  };

  const stride = width + 1;
  const corners = new Array<Vec3>(stride * (height + 1));
  for (let row = 0; row <= height; row++) {
    for (let col = 0; col <= width; col++) {
      corners[row * stride + col] = colour(col - 0.5, row - 0.5);
    }
  }

  const noise = gaussian(0n);
  const pixels = new Uint8Array(width * height * 3);

  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const c00 = corners[row * stride + col]!;
      const c10 = corners[row * stride + col + 1]!;
      const c01 = corners[(row + 1) * stride + col]!;
      const c11 = corners[(row + 1) * stride + col + 1]!;

      let rx: number;
      let gx: number;
      let bx: number;
      if (
        c00.x === c10.x &&
        c00.y === c10.y &&
        c00.z === c10.z &&
        c00.x === c01.x &&
        c00.y === c01.y &&
        c00.z === c01.z &&
        c00.x === c11.x &&
        c00.y === c11.y &&
        c00.z === c11.z
      ) {
        rx = c00.x;
        gx = c00.y;
        bx = c00.z;
      } else {
        rx = 0;
        gx = 0;
        bx = 0;
        for (let sy = 0; sy < 4; sy++) {
          for (let sx = 0; sx < 4; sx++) {
            const sample = colour(
              col - 0.5 + (sx + 0.5) / 4,
              row - 0.5 + (sy + 0.5) / 4
            );
            rx += sample.x;
            gx += sample.y;
            bx += sample.z;
          }
        }
        rx /= 16;
        gx /= 16;
        bx /= 16;
      }

      if (hideFromRow !== undefined && row >= hideFromRow) {
        rx = floor.x;
        gx = floor.y;
        bx = floor.z;
      }
      for (const [x0, y0, x1, y1] of occluders) {
        if (col >= x0 && col < x1 && row >= y0 && row < y1) {
          rx = 40;
          gx = 40;
          bx = 60;
        }
      }

      const idx = 3 * (row * width + col);
      pixels[idx] = Math.round(Math.min(Math.max(rx + 2 * noise(), 0), 255));
      pixels[idx + 1] = Math.round(Math.min(Math.max(gx + 2 * noise(), 0), 255));
      pixels[idx + 2] = Math.round(Math.min(Math.max(bx + 2 * noise(), 0), 255));
    }
  }

  return { width, height, pixels };
}

function makeSmallFrame(time: number, byteAt: (i: number) => number): CameraFrame {
  const width = 7;
  const height = 3;
  const rgba = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const rgb = 3 * (row * width + col);
      const o = 4 * (row * width + col);
      rgba[o] = byteAt(rgb);
      rgba[o + 1] = byteAt(rgb + 1);
      rgba[o + 2] = byteAt(rgb + 2);
      rgba[o + 3] = 255;
    }
  }
  return { width, height, time, rgba };
}

describe("CourtLineRefiner (ported from CourtLineRefinerTests.swift)", () => {
  it("keeps Swift's sample indices and uses the back wall only for clearance", () => {
    const painted = [
      ["short", "painted", "y", 5.465, 0, 6.4],
      ["left_box_rear", "painted", "y", 7.115, 0, 1.625],
      ["right_box_rear", "painted", "y", 7.115, 4.775, 6.4],
      ["half", "painted", "x", 3.2, 5.465, 9.75],
      ["left_box_side", "painted", "x", 1.625, 5.465, 7.115],
      ["right_box_side", "painted", "x", 4.775, 5.465, 7.115],
    ];
    const junctions = [
      ["front", "junction", "y", 0, 0, 6.4],
      ["left_wall", "junction", "x", 0, 0, 9.75],
      ["right_wall", "junction", "x", 6.4, 0, 9.75],
    ];
    const back = ["back", "backWall", "y", 9.75, 0, 6.4];
    const describeLine = (line: CourtLineFeature) => [
      line.name, line.kind, line.axis, line.value, line.start, line.end,
    ];
    expect(CourtLineFeature.painted.map(describeLine)).toEqual(painted);
    expect(CourtLineFeature.junctions.map(describeLine)).toEqual(junctions);
    expect(describeLine(CourtLineFeature.backWall)).toEqual(back);
    expect(CourtLineFeature.measured.map(describeLine)).toEqual([...painted, ...junctions]);
    expect(CourtLineFeature.all.map(describeLine)).toEqual([...painted, ...junctions, back]);
  });

  it("recovers the true court from a perturbed fit (red on wood)", () => {
    const truth = trueHomography();
    const start = perturbedHomography(1n);
    expect(worstLineGapPx(start, truth)).toBeGreaterThan(3.0);

    const refinement = CourtLineRefiner.refine(
      start,
      renderCourt(truth, { floor: WOOD, paint: RED })
    );
    expect(refinement.accepted, refinement.reason).toBe(true);
    const measured = [
      "short", "left_box_rear", "right_box_rear", "half", "left_box_side",
      "right_box_side", "front", "left_wall", "right_wall",
    ];
    expect(Object.keys(refinement.samplesPerLine)).toEqual(measured);
    expect(Object.keys(refinement.leaveOneOutShiftM)).toEqual(measured);
    expect(worstLineGapPx(refinement.homography, truth)).toBeLessThan(0.1);
  });

  it("recovers the true court from a perturbed fit (white on blue)", () => {
    const truth = trueHomography();
    const start = perturbedHomography(1n);
    expect(worstLineGapPx(start, truth)).toBeGreaterThan(3.0);

    const refinement = CourtLineRefiner.refine(
      start,
      renderCourt(truth, { floor: BLUE, paint: WHITE })
    );
    expect(refinement.accepted, refinement.reason).toBe(true);
    expect(worstLineGapPx(refinement.homography, truth)).toBeLessThan(0.1);
  });

  it("players standing on lines do not pull the fit", () => {
    const truth = trueHomography();
    const players: ReadonlyArray<readonly [number, number, number, number]> = [
      [630, 430, 680, 540],
      [300, 470, 340, 600],
      [880, 480, 930, 610],
    ];
    const refinement = CourtLineRefiner.refine(
      perturbedHomography(2n),
      renderCourt(truth, { occluders: players })
    );
    expect(refinement.accepted, refinement.reason).toBe(true);
    expect(worstLineGapPx(refinement.homography, truth)).toBeLessThan(0.15);
  });

  it("keeps the input fit when the image has no lines", () => {
    const start = perturbedHomography(1n);
    const noise = gaussian(3n);
    const pixels = new Uint8Array(SIZE.width * SIZE.height * 3);
    for (let i = 0; i < pixels.length; i++) {
      pixels[i] = Math.round(150 + 2 * noise());
    }
    const refinement = CourtLineRefiner.refine(start, {
      width: SIZE.width,
      height: SIZE.height,
      pixels,
    });
    expect(refinement.accepted).toBe(false);
    expect(refinement.homography.equals(start)).toBe(true);
  });

  it("keeps the input fit when only one direction of line is visible", () => {
    const truth = trueHomography();
    const image = renderCourt(truth, { walls: false, hideFromRow: 525 });
    const start = perturbedHomography(1n);
    const refinement = CourtLineRefiner.refine(start, image);
    expect(refinement.accepted).toBe(false);
    expect(refinement.homography.equals(start)).toBe(true);
  });

  it("median of frame copies matches a per-byte median", () => {
    for (const count of [5, 6]) {
      const copies = new CourtLineFrames();
      const rand = uniform(BigInt(count));
      const values: Uint8Array[] = [];
      for (let k = 0; k < count; k++) {
        const arr = new Uint8Array(63);
        for (let i = 0; i < 63; i++) arr[i] = Math.trunc(rand() * 255);
        values.push(arr);
        copies.offer(makeSmallFrame(k, (idx) => arr[idx]!));
      }

      const median = copies.median();
      expect(median).not.toBeNull();

      const expected = new Uint8Array(63);
      for (let idx = 0; idx < 63; idx++) {
        const sorted = values.map((v) => v[idx]!).sort((a, b) => a - b);
        expected[idx] =
          count % 2 === 1
            ? sorted[Math.trunc(count / 2)]!
            : Math.trunc(
                (sorted[Math.trunc(count / 2) - 1]! +
                  sorted[Math.trunc(count / 2)]! +
                  1) /
                  2
              );
      }
      expect(Array.from(median!.pixels)).toEqual(Array.from(expected));
    }
  });

  it("frame copies stay within capacity", () => {
    const copies = new CourtLineFrames();
    for (let k = 0; k < 40; k++) {
      copies.offer(makeSmallFrame(k * 0.18, () => 0));
    }
    expect(copies.count).toBe(CourtLineFrames.capacity);
    expect(new CourtLineFrames().median()).toBeNull();
  });
});
