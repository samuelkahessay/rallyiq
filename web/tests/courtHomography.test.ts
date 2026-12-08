import { describe, expect, it } from "vitest";
import {
  ALL_LANDMARKS,
  type CalibrationLandmark,
  CourtHomography,
  CourtHomographySolver,
  type CourtPoint,
  Matrix3,
  SquashCourtGeometry,
  type Vec2,
} from "../src/court";

// A hand-written ground-truth court->pixel homography (same as CourtHomographyTests.swift).
// Columns are (col0, col1, col2) so rows are [175,5,400],[10,80,200],[0,0.012,1].
const trueH = Matrix3.fromColumns(
  { x: 175, y: 10, z: 0 },
  { x: 5, y: 80, z: 0.012 },
  { x: 400, y: 200, z: 1 }
);

function project(court: Vec2): CourtPoint {
  const v = trueH.apply({ x: court.x, y: court.y, z: 1 });
  return { x: v.x / v.z, y: v.y / v.z };
}

/** Deterministic ±~1 px pseudo-noise (exact 64-bit LCG from CourtHomographyTests.swift). */
function makeNoise(): () => number {
  let seed = 0x9e3779b97f4a7c15n;
  const mask = (1n << 64n) - 1n;
  return () => {
    seed = (seed * 6364136223846793005n + 1442695040888963407n) & mask;
    return Number(seed >> 33n) / 2147483648 - 1.0;
  };
}

function landmarkPixels(
  noise?: () => number
): Partial<Record<CalibrationLandmark, CourtPoint>> {
  const out: Partial<Record<CalibrationLandmark, CourtPoint>> = {};
  for (const landmark of ALL_LANDMARKS) {
    const meters = SquashCourtGeometry.courtMeters(landmark);
    if (!meters) continue;
    let px = project(meters);
    if (noise) px = { x: px.x + noise(), y: px.y + noise() };
    out[landmark] = px;
  }
  return out;
}

describe("CourtHomography (ported from CourtHomographyTests.swift)", () => {
  it("recovers homography from clean landmarks", () => {
    const fit = CourtHomographySolver.fit(landmarkPixels());
    expect(fit).not.toBeNull();
    expect(fit!.quality).toBe("full");
    expect(fit!.inliers).toHaveLength(10);
    expect(fit!.reprojectionErrorPx).toBeLessThan(0.001);
  });

  it("recovers within noise", () => {
    const fit = CourtHomographySolver.fit(landmarkPixels(makeNoise()));
    expect(fit).not.toBeNull();
    expect(fit!.quality).toBe("full");
    expect(fit!.reprojectionErrorPx).toBeLessThan(3.0);
  });

  it("inverse round-trips", () => {
    const fit = CourtHomographySolver.fit(landmarkPixels())!;
    const t = SquashCourtGeometry.courtMeters("t_point")!;
    const back = fit.homography.courtMeters(fit.homography.pixel(t));
    expect(Math.abs(back.x - t.x)).toBeLessThanOrEqual(1e-6);
    expect(Math.abs(back.y - t.y)).toBeLessThanOrEqual(1e-6);
  });

  it("rejects gross outlier", () => {
    const points = landmarkPixels();
    points.t_point = { x: 50, y: 1050 };
    const fit = CourtHomographySolver.fit(points);
    expect(fit).not.toBeNull();
    expect(fit!.inliers).not.toContain("t_point");
    expect(fit!.reprojectionErrorPx).toBeLessThan(3.0);
  });

  it("returns null for fewer than four landmarks", () => {
    const kept = new Set(ALL_LANDMARKS.slice(0, 3));
    const all = landmarkPixels();
    const points: Partial<Record<CalibrationLandmark, CourtPoint>> = {};
    for (const k of kept) {
      points[k] = all[k];
    }
    expect(CourtHomographySolver.fit(points)).toBeNull();
  });

  it("geometry sanity accepts real perspective", () => {
    expect(new CourtHomography(trueH).projectsPlausibleCourt()).toBe(true);
  });

  it("geometry sanity accepts back corner behind wide-lens camera", () => {
    const wideLens = Matrix3.fromColumns(
      { x: 103.664317, y: 15.791521, z: 0.018690965 },
      { x: -40.371803, y: -89.109298, z: -0.105470445 },
      { x: 38.979546, y: 1003.009756, z: 1.0 }
    );
    const backCornerW = wideLens.apply({
      x: 0,
      y: SquashCourtGeometry.courtLengthM,
      z: 1,
    }).z;
    expect(backCornerW).toBeLessThan(0);
    expect(new CourtHomography(wideLens).projectsPlausibleCourt()).toBe(true);
  });

  it("geometry sanity rejects horizon-crossing fit", () => {
    const horizonCrossing = Matrix3.fromColumns(
      { x: 175, y: 10, z: 0 },
      { x: 5, y: 80, z: -0.2 },
      { x: 400, y: 200, z: 1 }
    );
    expect(new CourtHomography(horizonCrossing).projectsPlausibleCourt()).toBe(false);
  });
});
