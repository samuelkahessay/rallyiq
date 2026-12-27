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
const leftBox = serviceBoxSideM;
const rightBox = courtWidthM - serviceBoxSideM;

const landmarkCourtPointsM: Readonly<Record<CalibrationLandmark, Vec2>> = {
  front_left: { x: 0, y: 0 },
  front_right: { x: courtWidthM, y: 0 },
  short_left_wall: { x: 0, y: shortLineFromFrontM },
  short_left_outer: { x: leftBox, y: shortLineFromFrontM },
  t_point: { x: courtWidthM / 2, y: shortLineFromFrontM },
  short_right_outer: { x: rightBox, y: shortLineFromFrontM },
  short_right_wall: { x: courtWidthM, y: shortLineFromFrontM },
  service_left_rear: { x: leftBox, y: serviceLineFromFrontM },
  service_center_rear: { x: courtWidthM / 2, y: serviceLineFromFrontM },
  service_right_rear: { x: rightBox, y: serviceLineFromFrontM },
};

export type CourtLineAxis = "x" | "y";
export type CourtLineKind = "painted" | "junction" | "backWall";

interface CourtMarking {
  readonly name: string;
  readonly axis: CourtLineAxis;
  readonly value: number;
  readonly start: number;
  readonly end: number;
}

export interface CourtLineFeatureDef extends CourtMarking {
  readonly kind: CourtLineKind;
}

function marking(
  name: string,
  fixedAxis: CourtLineAxis,
  valueM: number,
  startM: number,
  endM: number
): CourtMarking {
  return { name, axis: fixedAxis, value: valueM, start: startM, end: endM };
}

const front = marking("front", "y", 0, 0, courtWidthM);
const back = marking("back", "y", courtLengthM, 0, courtWidthM);
const leftWall = marking("left_wall", "x", 0, 0, courtLengthM);
const rightWall = marking("right_wall", "x", courtWidthM, 0, courtLengthM);
const short = marking("short", "y", shortLineFromFrontM, 0, courtWidthM);
const half = marking("half", "x", courtWidthM / 2, shortLineFromFrontM, courtLengthM);
const leftBoxSide = marking("left_box_side", "x", leftBox, shortLineFromFrontM, serviceLineFromFrontM);
const leftBoxRear = marking("left_box_rear", "y", serviceLineFromFrontM, 0, leftBox);
const rightBoxSide = marking("right_box_side", "x", rightBox, shortLineFromFrontM, serviceLineFromFrontM);
const rightBoxRear = marking("right_box_rear", "y", serviceLineFromFrontM, rightBox, courtWidthM);

function pointOnLine({ axis, value }: CourtMarking, s: number, offset = 0): Vec2 {
  return axis === "x" ? { x: value + offset, y: s } : { x: s, y: value + offset };
}

const courtLines: readonly CourtLineSegment[] = [
  front, back, leftWall, rightWall, short, half,
  leftBoxSide, leftBoxRear, rightBoxSide, rightBoxRear,
].map((line) => ({
  start: pointOnLine(line, line.start),
  end: pointOnLine(line, line.end),
}));

export class CourtLineFeature implements CourtLineFeatureDef {
  readonly name: string;
  readonly axis: CourtLineAxis;
  readonly value: number;
  readonly start: number;
  readonly end: number;
  readonly kind: CourtLineKind;

  constructor(def: CourtLineFeatureDef) {
    this.name = def.name;
    this.axis = def.axis;
    this.value = def.value;
    this.start = def.start;
    this.end = def.end;
    this.kind = def.kind;
  }

  static readonly painted: readonly CourtLineFeature[] = [
    short, leftBoxRear, rightBoxRear, half, leftBoxSide, rightBoxSide,
  ].map((line) => new CourtLineFeature({ ...line, kind: "painted" }));

  static readonly junctions: readonly CourtLineFeature[] = [
    front, leftWall, rightWall,
  ].map((line) => new CourtLineFeature({ ...line, kind: "junction" }));

  static readonly backWall = new CourtLineFeature({ ...back, kind: "backWall" });

  static readonly measured: readonly CourtLineFeature[] = [
    ...CourtLineFeature.painted,
    ...CourtLineFeature.junctions,
  ];

  static readonly all: readonly CourtLineFeature[] = [
    ...CourtLineFeature.measured,
    CourtLineFeature.backWall,
  ];

  get courtLine(): Vec3 {
    return CourtLineFeature.courtLineFor(this.axis, this.value);
  }

  static courtLineFor(axis: CourtLineAxis, value: number): Vec3 {
    return axis === "x" ? { x: 1, y: 0, z: -value } : { x: 0, y: 1, z: -value };
  }

  courtPoint(s: number, offset = 0): Vec2 {
    return pointOnLine(this, s, offset);
  }
}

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
