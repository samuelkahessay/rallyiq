import {
  ALL_LANDMARKS,
  type CalibrationLandmark,
  type Vec2,
  type Vec3,
  vec3Cross,
  vec3Length,
} from "./types";

/** A straight court marking, endpoints in court metres, to project for the live overlay. */
export interface CourtLineSegment {
  readonly start: Vec2;
  readonly end: Vec2;
}

const courtWidthM = 6.4;
const courtLengthM = 9.75;
const lineWidthM = 0.05;

// World Squash specifies the floor lines by their edges (Specifications for Squash Courts,
// 5.05): the short line's rear edge is 4.26 m from the back wall, and each service box has
// internal sides of 1.60 m. Landmarks sit on line centres.
const shortLineRearEdgeFromBackM = 4.26;
const serviceBoxInternalSideM = 1.6;

/** Centre of the short line, from the front wall (5.465 m). */
const shortLineFromFrontM = courtLengthM - shortLineRearEdgeFromBackM - lineWidthM / 2;
/** Centre of a service box's inner side line, from its side wall (1.625 m). */
const serviceBoxSideM = serviceBoxInternalSideM + lineWidthM / 2;
/** Centre of the service boxes' rear lines, from the front wall (7.115 m). */
const serviceLineFromFrontM =
  courtLengthM - shortLineRearEdgeFromBackM + serviceBoxInternalSideM + lineWidthM / 2;

const landmarkCourtPointsM: Readonly<Record<CalibrationLandmark, Vec2>> = {
  front_left: { x: 0, y: 0 },
  front_right: { x: courtWidthM, y: 0 },
  short_left_wall: { x: 0, y: shortLineFromFrontM },
  short_left_outer: { x: serviceBoxSideM, y: shortLineFromFrontM },
  t_point: { x: courtWidthM / 2, y: shortLineFromFrontM },
  short_right_outer: { x: courtWidthM - serviceBoxSideM, y: shortLineFromFrontM },
  short_right_wall: { x: courtWidthM, y: shortLineFromFrontM },
  service_left_rear: { x: serviceBoxSideM, y: serviceLineFromFrontM },
  service_center_rear: { x: courtWidthM / 2, y: serviceLineFromFrontM },
  service_right_rear: { x: courtWidthM - serviceBoxSideM, y: serviceLineFromFrontM },
};

function seg(ax: number, ay: number, bx: number, by: number): CourtLineSegment {
  return { start: { x: ax, y: ay }, end: { x: bx, y: by } };
}

const leftBox = serviceBoxSideM;
const rightBox = courtWidthM - serviceBoxSideM;

const courtLines: readonly CourtLineSegment[] = [
  seg(0, 0, courtWidthM, 0), // front (front-wall base)
  seg(0, courtLengthM, courtWidthM, courtLengthM), // back
  seg(0, 0, 0, courtLengthM), // left side
  seg(courtWidthM, 0, courtWidthM, courtLengthM), // right side
  seg(0, shortLineFromFrontM, courtWidthM, shortLineFromFrontM), // short line
  seg(courtWidthM / 2, shortLineFromFrontM, courtWidthM / 2, courtLengthM), // half-court line
  seg(leftBox, shortLineFromFrontM, leftBox, serviceLineFromFrontM), // left service box (inner)
  seg(0, serviceLineFromFrontM, leftBox, serviceLineFromFrontM), // left service line
  seg(rightBox, shortLineFromFrontM, rightBox, serviceLineFromFrontM), // right service box (inner)
  seg(rightBox, serviceLineFromFrontM, courtWidthM, serviceLineFromFrontM), // right service line
];

function normalized3(v: Vec3): Vec3 {
  const len = vec3Length(v);
  if (len <= 0) return { x: 0, y: 0, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export const SquashCourtGeometry = {
  courtWidthM,
  courtLengthM,
  lineWidthM,
  shortLineRearEdgeFromBackM,
  serviceBoxInternalSideM,
  shortLineFromFrontM,
  serviceBoxSideM,
  serviceLineFromFrontM,
  tPointM: { x: courtWidthM / 2, y: shortLineFromFrontM } as Vec2,
  courtLines,

  courtMeters(landmark: CalibrationLandmark): Vec2 | null {
    return landmarkCourtPointsM[landmark] ?? null;
  },

  derivedLandmarks(
    frontLeft: Vec3,
    frontRight: Vec3,
    floorNormal: Vec3
  ): Record<CalibrationLandmark, Vec3> {
    const courtX = normalized3({
      x: frontRight.x - frontLeft.x,
      y: frontRight.y - frontLeft.y,
      z: frontRight.z - frontLeft.z,
    });
    const courtForward = normalized3(vec3Cross(normalized3(floorNormal), courtX));

    const out = {} as Record<CalibrationLandmark, Vec3>;
    for (const landmark of ALL_LANDMARKS) {
      const courtPoint = landmarkCourtPointsM[landmark];
      out[landmark] = {
        x: frontLeft.x + courtX.x * courtPoint.x + courtForward.x * courtPoint.y,
        y: frontLeft.y + courtX.y * courtPoint.x + courtForward.y * courtPoint.y,
        z: frontLeft.z + courtX.z * courtPoint.x + courtForward.z * courtPoint.y,
      };
    }
    return out;
  },

  cornerSeparationError(frontLeft: Vec3, frontRight: Vec3): number {
    return (
      vec3Length({
        x: frontRight.x - frontLeft.x,
        y: frontRight.y - frontLeft.y,
        z: frontRight.z - frontLeft.z,
      }) - courtWidthM
    );
  },
} as const;
