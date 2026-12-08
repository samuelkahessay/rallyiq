export type CalibrationLandmark =
  | "front_left"
  | "front_right"
  | "service_center_rear"
  | "service_left_rear"
  | "service_right_rear"
  | "short_left_outer"
  | "short_left_wall"
  | "short_right_outer"
  | "short_right_wall"
  | "t_point";

/** Alphabetical order matching `CalibrationLandmark.allCases` in Swift. */
export const ALL_LANDMARKS: readonly CalibrationLandmark[] = [
  "front_left",
  "front_right",
  "service_center_rear",
  "service_left_rear",
  "service_right_rear",
  "short_left_outer",
  "short_left_wall",
  "short_right_outer",
  "short_right_wall",
  "t_point",
];

/**
 * Frozen heatmap channel order matching `VisionCourtKeypointDetector.landmarkOrder`
 * and `fit_court.ORDER`.
 */
export const LANDMARK_ORDER: readonly CalibrationLandmark[] = [
  "front_left",
  "front_right",
  "short_left_wall",
  "short_left_outer",
  "t_point",
  "short_right_outer",
  "short_right_wall",
  "service_left_rear",
  "service_center_rear",
  "service_right_rear",
];

export const LANDMARK_ORDER_FINGERPRINT = LANDMARK_ORDER.join(",");

export type CalibrationQuality = "full" | "degraded" | "insufficient";

/** Limits shared by manual calibration and the auto-calibration fit (`CalibrationData`). */
export const CalibrationData = {
  landmarkNames: ALL_LANDMARKS,
  minimumVisibleLandmarks: 8,
  minimumDegradedVisibleLandmarks: 4,
  maximumSkippedLandmarks: 2,
  maximumReprojectionErrorPx: 80.0,
} as const;

export interface CourtPoint {
  readonly x: number;
  readonly y: number;
}

export interface PlanarVector {
  readonly x: number;
  readonly y: number;
}

export interface Vec2 {
  readonly x: number;
  readonly y: number;
}

export interface Vec3 {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface Size {
  readonly width: number;
  readonly height: number;
}

export interface Rect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface CourtKeypoint {
  readonly position: PlanarVector;
  readonly confidence: number;
}

export interface CourtKeypointObservation {
  readonly keypoints: Partial<Record<CalibrationLandmark, CourtKeypoint>>;
}

/**
 * An 8-bit RGB image the line refiner reads: interleaved, row-major, top-left origin,
 * in the same pixel space as the Court Lock homography.
 */
export interface CourtLineImage {
  readonly width: number;
  readonly height: number;
  /** `width * height * 3` bytes, R G B per pixel. */
  readonly pixels: Uint8Array;
}

/**
 * One upright video frame delivered to the Court Lock pipeline.
 * Carries either 8-bit RGB (`width * height * 3`) or 8-bit RGBA (`width * height * 4`).
 */
export interface CameraFrame {
  readonly width: number;
  readonly height: number;
  /** Monotonic frame timestamp in seconds. */
  readonly time: number;
  readonly rgb?: Uint8Array;
  readonly rgba?: Uint8Array | Uint8ClampedArray;
}

/** Row-major 3x3 double-precision matrix (`CourtLineRefiner.swift`'s `Matrix3`). */
export class Matrix3 {
  readonly m: readonly [
    number, number, number,
    number, number, number,
    number, number, number,
  ];

  constructor(
    rows: readonly [
      number, number, number,
      number, number, number,
      number, number, number,
    ]
  ) {
    this.m = rows;
  }

  /** Build from column vectors `(col0, col1, col2)`, matching `simd_double3x3(columns:)`. */
  static fromColumns(col0: Vec3, col1: Vec3, col2: Vec3): Matrix3 {
    return new Matrix3([
      col0.x, col1.x, col2.x,
      col0.y, col1.y, col2.y,
      col0.z, col1.z, col2.z,
    ]);
  }

  at(row: number, col: number): number {
    return this.m[3 * row + col]!;
  }

  multiply(b: Matrix3): Matrix3 {
    const a = this.m;
    const bm = b.m;
    return new Matrix3([
      a[0] * bm[0] + a[1] * bm[3] + a[2] * bm[6],
      a[0] * bm[1] + a[1] * bm[4] + a[2] * bm[7],
      a[0] * bm[2] + a[1] * bm[5] + a[2] * bm[8],

      a[3] * bm[0] + a[4] * bm[3] + a[5] * bm[6],
      a[3] * bm[1] + a[4] * bm[4] + a[5] * bm[7],
      a[3] * bm[2] + a[4] * bm[5] + a[5] * bm[8],

      a[6] * bm[0] + a[7] * bm[3] + a[8] * bm[6],
      a[6] * bm[1] + a[7] * bm[4] + a[8] * bm[7],
      a[6] * bm[2] + a[7] * bm[5] + a[8] * bm[8],
    ]);
  }

  divide(s: number): Matrix3 {
    const m = this.m;
    return new Matrix3([
      m[0] / s, m[1] / s, m[2] / s,
      m[3] / s, m[4] / s, m[5] / s,
      m[6] / s, m[7] / s, m[8] / s,
    ]);
  }

  get frobenius(): number {
    let sum = 0;
    for (let i = 0; i < 9; i++) {
      const v = this.m[i]!;
      sum += v * v;
    }
    return Math.sqrt(sum);
  }

  normalizedByLast(): Matrix3 {
    return this.divide(this.m[8]);
  }

  get determinant(): number {
    const [a, b, c, d, e, f, g, h, i] = this.m;
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  }

  inverseOrNull(): Matrix3 | null {
    const [a, b, c, d, e, f, g, h, i] = this.m;
    const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (det === 0 || !Number.isFinite(det)) {
      return null;
    }
    const invDet = 1 / det;
    const inv: [
      number, number, number,
      number, number, number,
      number, number, number,
    ] = [
      (e * i - f * h) * invDet,
      (c * h - b * i) * invDet,
      (b * f - c * e) * invDet,
      (f * g - d * i) * invDet,
      (a * i - c * g) * invDet,
      (c * d - a * f) * invDet,
      (d * h - e * g) * invDet,
      (b * g - a * h) * invDet,
      (a * e - b * d) * invDet,
    ];
    for (let k = 0; k < 9; k++) {
      if (!Number.isFinite(inv[k])) return null;
    }
    return new Matrix3(inv);
  }

  inverse(): Matrix3 {
    const inv = this.inverseOrNull();
    if (inv === null) {
      return new Matrix3([NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN]);
    }
    return inv;
  }

  /** M * v (v a column vector). */
  apply(v: Vec3): Vec3 {
    const m = this.m;
    return {
      x: m[0] * v.x + m[1] * v.y + m[2] * v.z,
      y: m[3] * v.x + m[4] * v.y + m[5] * v.z,
      z: m[6] * v.x + m[7] * v.y + m[8] * v.z,
    };
  }

  /** v * M (v a row vector), how a line transforms. */
  leftMultiply(v: Vec3): Vec3 {
    const m = this.m;
    return {
      x: v.x * m[0] + v.y * m[3] + v.z * m[6],
      y: v.x * m[1] + v.y * m[4] + v.z * m[7],
      z: v.x * m[2] + v.y * m[5] + v.z * m[8],
    };
  }

  project(p: Vec2): Vec2 {
    const v = this.apply({ x: p.x, y: p.y, z: 1 });
    return { x: v.x / v.z, y: v.y / v.z };
  }

  equals(other: Matrix3): boolean {
    for (let i = 0; i < 9; i++) {
      if (this.m[i] !== other.m[i]) return false;
    }
    return true;
  }
}

export function vec2Distance(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function vec2Length(v: Vec2): number {
  return Math.hypot(v.x, v.y);
}

export function vec2Dot(a: Vec2, b: Vec2): number {
  return a.x * b.x + a.y * b.y;
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function vec3Length(v: Vec3): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

/** Banker's rounding (round half to even), matching Swift `.rounded(.toNearestOrEven)` and NumPy `np.round`. */
export function roundToNearestOrEven(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}
