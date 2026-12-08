import { SquashCourtGeometry } from "./squashCourtGeometry";
import {
  ALL_LANDMARKS,
  CalibrationData,
  type CalibrationLandmark,
  type CalibrationQuality,
  type CourtPoint,
  Matrix3,
  type Vec2,
  vec2Distance,
  vec2Length,
} from "./types";

/**
 * A 3x3 homography between squash-court metres and image pixels, with a precomputed inverse.
 * Direct port of `RallyIQ/Models/CourtHomography.swift`.
 */
export class CourtHomography {
  readonly courtToPixel: Matrix3;
  readonly pixelToCourt: Matrix3;

  constructor(courtToPixel: Matrix3) {
    this.courtToPixel = courtToPixel;
    this.pixelToCourt = courtToPixel.inverse();
  }

  /** Project a court-space point (metres) to image pixels. */
  pixel(courtMeters: Vec2): CourtPoint {
    const v = this.courtToPixel.apply({ x: courtMeters.x, y: courtMeters.y, z: 1 });
    return { x: v.x / v.z, y: v.y / v.z };
  }

  /** Map an image pixel back to court space (metres). */
  courtMeters(pixel: CourtPoint): Vec2 {
    const v = this.pixelToCourt.apply({ x: pixel.x, y: pixel.y, z: 1 });
    return { x: v.x / v.z, y: v.y / v.z };
  }

  /**
   * Absolute-geometry sanity for an auto-fitted homography. Every landmark must lie in front of
   * the camera (one homogeneous-`w` sign), and the part of the court in front of the camera must
   * project to a convex, consistently wound shape.
   */
  projectsPlausibleCourt(): boolean {
    const w = (m: Vec2): number =>
      this.courtToPixel.apply({ x: m.x, y: m.y, z: 1 }).z;

    const landmarkW: number[] = [];
    for (const landmark of ALL_LANDMARKS) {
      const m = SquashCourtGeometry.courtMeters(landmark);
      if (m) landmarkW.push(w(m));
    }
    const first = landmarkW[0];
    if (first === undefined) return false;
    const firstPositive = first > 0;
    let maxAbsW = 0;
    for (const val of landmarkW) {
      const absVal = Math.abs(val);
      if (absVal <= 1e-9 || (val > 0) !== firstPositive) {
        return false; // a landmark on or behind the horizon
      }
      if (absVal > maxAbsW) maxAbsW = absVal;
    }

    const front = firstPositive ? 1 : -1;
    const epsilon = 1e-3 * (maxAbsW > 0 ? maxAbsW : 1);

    // Clip the court rectangle to the half-plane in front of the camera.
    const width = SquashCourtGeometry.courtWidthM;
    const length = SquashCourtGeometry.courtLengthM;
    const corners: readonly Vec2[] = [
      { x: 0, y: 0 },
      { x: width, y: 0 },
      { x: width, y: length },
      { x: 0, y: length },
    ];
    const visible: Vec2[] = [];
    for (let i = 0; i < 4; i++) {
      const a = corners[i]!;
      const b = corners[(i + 1) % 4]!;
      const wa = front * w(a);
      const wb = front * w(b);
      if (wa > epsilon) visible.push(a);
      if ((wa > epsilon) !== (wb > epsilon)) {
        const t = (epsilon - wa) / (wb - wa);
        visible.push({
          x: a.x + t * (b.x - a.x),
          y: a.y + t * (b.y - a.y),
        });
      }
    }
    if (visible.length < 3) return false;

    // Convex + consistently wound + non-degenerate: every consecutive turn must share a sign.
    const projected: Vec2[] = visible.map((m) => this.courtToPixel.project(m));
    let windingSign = 0;
    for (let i = 0; i < projected.length; i++) {
      const a = projected[i]!;
      const b = projected[(i + 1) % projected.length]!;
      const c = projected[(i + 2) % projected.length]!;
      const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
      if (Math.abs(cross) <= 1e-6) return false; // collinear / collapsed vertex
      const sign = cross > 0 ? 1 : -1;
      if (windingSign === 0) windingSign = sign;
      else if (sign !== windingSign) return false; // non-convex (bow-tie / fold)
    }
    return true;
  }

  equals(other: CourtHomography): boolean {
    return this.courtToPixel.equals(other.courtToPixel);
  }
}

export interface CourtCalibrationFit {
  readonly homography: CourtHomography;
  /** Landmarks that survived outlier rejection and were used in the final fit. */
  readonly inliers: readonly CalibrationLandmark[];
  /** RMS reprojection error (pixels) of the inliers. */
  readonly reprojectionErrorPx: number;
  readonly quality: CalibrationQuality;
}

/**
 * On-device court homography solver: normalized DLT + greedy outlier rejection.
 * Direct port of `CourtHomographySolver` in `RallyIQ/Models/CourtHomography.swift`.
 */
export const CourtHomographySolver = {
  maxReprojectionErrorPx: CalibrationData.maximumReprojectionErrorPx,

  fit(
    landmarksPx: Partial<Record<CalibrationLandmark, CourtPoint>>
  ): CourtCalibrationFit | null {
    const items: Array<{ landmark: CalibrationLandmark; court: Vec2; pixel: Vec2 }> = [];
    for (const landmark of ALL_LANDMARKS) {
      const px = landmarksPx[landmark];
      if (!px) continue;
      const m = SquashCourtGeometry.courtMeters(landmark);
      if (!m) continue;
      items.push({ landmark, court: m, pixel: { x: px.x, y: px.y } });
    }
    if (items.length < 4) return null;

    const working = [...items];
    while (working.length >= 4) {
      const H = CourtHomographySolver.solve(
        working.map((item) => item.court),
        working.map((item) => item.pixel)
      );
      if (!H) return null;

      let worstIndex = -1;
      let worstError = 0;
      let sumSquared = 0;
      for (let index = 0; index < working.length; index++) {
        const item = working[index]!;
        const projected = CourtHomographySolver.apply(H, item.court);
        const error = vec2Distance(projected, item.pixel);
        sumSquared += error * error;
        if (error > worstError) {
          worstError = error;
          worstIndex = index;
        }
      }

      if (worstError <= CourtHomographySolver.maxReprojectionErrorPx) {
        const rms = Math.sqrt(sumSquared / working.length);
        const quality: CalibrationQuality =
          working.length >= CalibrationData.minimumVisibleLandmarks
            ? "full"
            : working.length >= CalibrationData.minimumDegradedVisibleLandmarks
              ? "degraded"
              : "insufficient";
        return {
          homography: new CourtHomography(H),
          inliers: working.map((item) => item.landmark),
          reprojectionErrorPx: rms,
          quality,
        };
      }

      if (working.length <= 4) return null;
      working.splice(worstIndex, 1);
    }
    return null;
  },

  solve(court: readonly Vec2[], pixel: readonly Vec2[]): Matrix3 | null {
    if (court.length !== pixel.length || court.length < 4) return null;
    const tSrc = CourtHomographySolver.normalization(court);
    const tDst = CourtHomographySolver.normalization(pixel);
    const src = court.map((p) => CourtHomographySolver.apply(tSrc, p));
    const dst = pixel.map((p) => CourtHomographySolver.apply(tDst, p));

    // A * h = b, h = [h11,h12,h13,h21,h22,h23,h31,h32], h33 fixed at 1. Column-major A.
    const count = court.length;
    const rows = 2 * count;
    const cols = 8;
    const a = new Float64Array(rows * cols);
    const b = new Float64Array(rows);
    const set = (r: number, c: number, value: number) => {
      a[r + c * rows] = value;
    };

    for (let i = 0; i < count; i++) {
      const { x, y } = src[i]!;
      const { x: u, y: v } = dst[i]!;
      const r1 = 2 * i;
      const r2 = 2 * i + 1;
      set(r1, 0, x);
      set(r1, 1, y);
      set(r1, 2, 1);
      set(r1, 6, -x * u);
      set(r1, 7, -y * u);
      b[r1] = u;

      set(r2, 3, x);
      set(r2, 4, y);
      set(r2, 5, 1);
      set(r2, 6, -x * v);
      set(r2, 7, -y * v);
      b[r2] = v;
    }

    const h = CourtHomographySolver.solveLeastSquares(a, rows, cols, b);
    if (!h) return null;

    const hNorm = new Matrix3([
      h[0]!, h[1]!, h[2]!,
      h[3]!, h[4]!, h[5]!,
      h[6]!, h[7]!, 1,
    ]);
    const tDstInv = tDst.inverseOrNull();
    if (!tDstInv) return null;
    return tDstInv.multiply(hNorm).multiply(tSrc);
  },

  apply(h: Matrix3, p: Vec2): Vec2 {
    return h.project(p);
  },

  normalization(points: readonly Vec2[]): Matrix3 {
    const n = points.length;
    let sumX = 0;
    let sumY = 0;
    for (const p of points) {
      sumX += p.x;
      sumY += p.y;
    }
    const cx = sumX / n;
    const cy = sumY / n;
    let sumDist = 0;
    for (const p of points) {
      sumDist += vec2Length({ x: p.x - cx, y: p.y - cy });
    }
    const meanDistance = sumDist / n;
    const scale = meanDistance > 1e-9 ? Math.SQRT2 / meanDistance : 1.0;
    return new Matrix3([
      scale, 0, -scale * cx,
      0, scale, -scale * cy,
      0, 0, 1,
    ]);
  },

  solveLeastSquares(
    a: Float64Array,
    rows: number,
    cols: number,
    b: Float64Array
  ): number[] | null {
    const ata: number[][] = Array.from({ length: cols }, () => new Array<number>(cols).fill(0));
    const atb = new Array<number>(cols).fill(0);
    for (let i = 0; i < rows; i++) {
      const bi = b[i]!;
      for (let j = 0; j < cols; j++) {
        const aij = a[i + j * rows]!;
        atb[j] = atb[j]! + aij * bi;
        const rowJ = ata[j]!;
        for (let k = 0; k < cols; k++) {
          rowJ[k] = rowJ[k]! + aij * a[i + k * rows]!;
        }
      }
    }
    return CourtHomographySolver.gaussSolve(ata, atb);
  },

  gaussSolve(matrix: number[][], rhs: number[]): number[] | null {
    const n = rhs.length;
    const a = matrix.map((row) => [...row]);
    const b = [...rhs];

    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let row = col + 1; row < n; row++) {
        if (Math.abs(a[row]![col]!) > Math.abs(a[pivot]![col]!)) {
          pivot = row;
        }
      }
      if (Math.abs(a[pivot]![col]!) < 1e-12) return null; // singular / collinear
      if (pivot !== col) {
        const tmpRow = a[col]!;
        a[col] = a[pivot]!;
        a[pivot] = tmpRow;
        const tmpB = b[col]!;
        b[col] = b[pivot]!;
        b[pivot] = tmpB;
      }
      const pivotRow = a[col]!;
      const pivotVal = pivotRow[col]!;
      for (let row = 0; row < n; row++) {
        if (row === col) continue;
        const curRow = a[row]!;
        const factor = curRow[col]! / pivotVal;
        if (factor === 0) continue;
        for (let c = col; c < n; c++) {
          curRow[c] = curRow[c]! - factor * pivotRow[c]!;
        }
        b[row] = b[row]! - factor * b[col]!;
      }
    }

    const out = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      out[i] = b[i]! / a[i]![i]!;
    }
    return out;
  },
} as const;
