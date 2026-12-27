import { describe, expect, it } from "vitest";
import {
  ALL_LANDMARKS,
  SquashCourtGeometry,
  type Vec3,
} from "../src/court";

function expectVec3Close(actual: Vec3 | undefined, expected: Vec3, accuracy = 0.001) {
  expect(actual).toBeDefined();
  expect(Math.abs(actual!.x - expected.x)).toBeLessThanOrEqual(accuracy);
  expect(Math.abs(actual!.y - expected.y)).toBeLessThanOrEqual(accuracy);
  expect(Math.abs(actual!.z - expected.z)).toBeLessThanOrEqual(accuracy);
}

describe("SquashCourtGeometry (ported from SquashCourtGeometryTests.swift)", () => {
  it("provides the ten court markings in Swift overlay order and direction", () => {
    const endpoints = SquashCourtGeometry.courtLines.map(({ start, end }) => [
      start.x, start.y, end.x, end.y,
    ]);
    expect(endpoints).toEqual([
      [0, 0, 6.4, 0],
      [0, 9.75, 6.4, 9.75],
      [0, 0, 0, 9.75],
      [6.4, 0, 6.4, 9.75],
      [0, 5.465, 6.4, 5.465],
      [3.2, 5.465, 3.2, 9.75],
      [1.625, 5.465, 1.625, 7.115],
      [0, 7.115, 1.625, 7.115],
      [4.775, 5.465, 4.775, 7.115],
      [4.775, 7.115, 6.4, 7.115],
    ]);
  });

  it("derivedLandmarks mirror Python court geometry", () => {
    const frontLeft: Vec3 = { x: -3.2, y: 0, z: 0 };
    const frontRight: Vec3 = { x: 3.2, y: 0, z: 0 };
    const floorNormal: Vec3 = { x: 0, y: 1, z: 0 };

    const landmarks = SquashCourtGeometry.derivedLandmarks(
      frontLeft,
      frontRight,
      floorNormal
    );

    expect(Object.keys(landmarks)).toHaveLength(ALL_LANDMARKS.length);
    expectVec3Close(landmarks.front_left, { x: -3.2, y: 0, z: 0 });
    expectVec3Close(landmarks.front_right, { x: 3.2, y: 0, z: 0 });
    expectVec3Close(landmarks.short_left_wall, { x: -3.2, y: 0, z: -5.465 });
    expectVec3Close(landmarks.short_left_outer, { x: -1.575, y: 0, z: -5.465 });
    expectVec3Close(landmarks.t_point, { x: 0, y: 0, z: -5.465 });
    expectVec3Close(landmarks.short_right_outer, { x: 1.575, y: 0, z: -5.465 });
    expectVec3Close(landmarks.short_right_wall, { x: 3.2, y: 0, z: -5.465 });
    expectVec3Close(landmarks.service_left_rear, { x: -1.575, y: 0, z: -7.115 });
    expectVec3Close(landmarks.service_center_rear, { x: 0, y: 0, z: -7.115 });
    expectVec3Close(landmarks.service_right_rear, { x: 1.575, y: 0, z: -7.115 });
  });

  it("cornerSeparationError uses Python court width", () => {
    const frontLeft: Vec3 = { x: -3.2, y: 0, z: 0 };
    const frontRight: Vec3 = { x: 3.2, y: 0, z: 0 };
    const tooWide: Vec3 = { x: 3.45, y: 0, z: 0 };

    expect(
      Math.abs(SquashCourtGeometry.cornerSeparationError(frontLeft, frontRight))
    ).toBeLessThanOrEqual(0.001);
    expect(
      Math.abs(SquashCourtGeometry.cornerSeparationError(frontLeft, tooWide) - 0.25)
    ).toBeLessThanOrEqual(0.001);
  });
});
