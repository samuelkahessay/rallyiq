import { CourtHomography } from "./courtHomography";
import { SquashCourtGeometry } from "./squashCourtGeometry";
import {
  ALL_LANDMARKS,
  type CourtLineImage,
  Matrix3,
  roundToNearestOrEven,
  type Vec2,
  type Vec3,
  vec2Distance,
  vec2Dot,
  vec2Length,
  vec3Dot,
  vec3Length,
} from "./types";

export type CourtLineAxis = "x" | "y";
export type CourtLineKind = "painted" | "junction" | "backWall";

export interface CourtLineFeatureDef {
  readonly name: string;
  readonly axis: CourtLineAxis;
  readonly value: number;
  readonly start: number;
  readonly end: number;
  readonly kind: CourtLineKind;
}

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
    new CourtLineFeature({
      name: "short",
      axis: "y",
      value: SquashCourtGeometry.shortLineFromFrontM,
      start: 0,
      end: SquashCourtGeometry.courtWidthM,
      kind: "painted",
    }),
    new CourtLineFeature({
      name: "left_box_rear",
      axis: "y",
      value: SquashCourtGeometry.serviceLineFromFrontM,
      start: 0,
      end: SquashCourtGeometry.serviceBoxSideM,
      kind: "painted",
    }),
    new CourtLineFeature({
      name: "right_box_rear",
      axis: "y",
      value: SquashCourtGeometry.serviceLineFromFrontM,
      start: SquashCourtGeometry.courtWidthM - SquashCourtGeometry.serviceBoxSideM,
      end: SquashCourtGeometry.courtWidthM,
      kind: "painted",
    }),
    new CourtLineFeature({
      name: "half",
      axis: "x",
      value: SquashCourtGeometry.courtWidthM / 2,
      start: SquashCourtGeometry.shortLineFromFrontM,
      end: SquashCourtGeometry.courtLengthM,
      kind: "painted",
    }),
    new CourtLineFeature({
      name: "left_box_side",
      axis: "x",
      value: SquashCourtGeometry.serviceBoxSideM,
      start: SquashCourtGeometry.shortLineFromFrontM,
      end: SquashCourtGeometry.serviceLineFromFrontM,
      kind: "painted",
    }),
    new CourtLineFeature({
      name: "right_box_side",
      axis: "x",
      value: SquashCourtGeometry.courtWidthM - SquashCourtGeometry.serviceBoxSideM,
      start: SquashCourtGeometry.shortLineFromFrontM,
      end: SquashCourtGeometry.serviceLineFromFrontM,
      kind: "painted",
    }),
  ];

  static readonly junctions: readonly CourtLineFeature[] = [
    new CourtLineFeature({
      name: "front",
      axis: "y",
      value: 0,
      start: 0,
      end: SquashCourtGeometry.courtWidthM,
      kind: "junction",
    }),
    new CourtLineFeature({
      name: "left_wall",
      axis: "x",
      value: 0,
      start: 0,
      end: SquashCourtGeometry.courtLengthM,
      kind: "junction",
    }),
    new CourtLineFeature({
      name: "right_wall",
      axis: "x",
      value: SquashCourtGeometry.courtWidthM,
      start: 0,
      end: SquashCourtGeometry.courtLengthM,
      kind: "junction",
    }),
  ];

  static readonly backWall = new CourtLineFeature({
    name: "back",
    axis: "y",
    value: SquashCourtGeometry.courtLengthM,
    start: 0,
    end: SquashCourtGeometry.courtWidthM,
    kind: "backWall",
  });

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
    return this.axis === "x"
      ? { x: this.value + offset, y: s }
      : { x: s, y: this.value + offset };
  }
}

export interface CourtLineRefinement {
  readonly input: CourtHomography;
  readonly homography: CourtHomography;
  readonly accepted: boolean;
  readonly reason: string;
  readonly samplesPerLine: Readonly<Record<string, number>>;
  readonly medianResidualBeforePx?: number;
  readonly medianResidualAfterPx?: number;
  readonly leaveOneOutShiftM: Readonly<Record<string, number>>;
  readonly maxLandmarkShiftPx?: number;
}

export interface CourtFitRefining {
  refine(homography: CourtHomography, image: CourtLineImage): CourtLineRefinement;
}

export interface LineSamples {
  points: Vec2[];
  lines: Vec3[];
  weights: number[];
  /** Index into `CourtLineFeature.measured`, or -1 for a prior row. */
  features: number[];
}

function emptySamples(): LineSamples {
  return { points: [], lines: [], weights: [], features: [] };
}

function stackSamples(a: LineSamples, b: LineSamples): LineSamples {
  return {
    points: [...a.points, ...b.points],
    lines: [...a.lines, ...b.lines],
    weights: [...a.weights, ...b.weights],
    features: [...a.features, ...b.features],
  };
}

function dropFeature(samples: LineSamples, feature: number): LineSamples {
  const out = emptySamples();
  for (let i = 0; i < samples.points.length; i++) {
    if (samples.features[i] !== feature) {
      out.points.push(samples.points[i]!);
      out.lines.push(samples.lines[i]!);
      out.weights.push(samples.weights[i]!);
      out.features.push(samples.features[i]!);
    }
  }
  return out;
}

/** Bilinear RGB sample at a pixel position, clamped to the image as in Swift and Python. */
export function bilinearSample(image: CourtLineImage, p: Vec2): Vec3 {
  const x = Math.min(Math.max(p.x, 0), image.width - 1.001);
  const y = Math.min(Math.max(p.y, 0), image.height - 1.001);
  const x0 = Math.trunc(x);
  const y0 = Math.trunc(y);
  const fx = x - x0;
  const fy = y - y0;
  const w = image.width;
  const px = image.pixels;

  const i00 = 3 * (y0 * w + x0);
  const i10 = i00 + 3;
  const i01 = 3 * ((y0 + 1) * w + x0);
  const i11 = i01 + 3;

  const oneMinusFx = 1 - fx;
  const oneMinusFy = 1 - fy;

  const topR = px[i00]! * oneMinusFx + px[i10]! * fx;
  const topG = px[i00 + 1]! * oneMinusFx + px[i10 + 1]! * fx;
  const topB = px[i00 + 2]! * oneMinusFx + px[i10 + 2]! * fx;

  const botR = px[i01]! * oneMinusFx + px[i11]! * fx;
  const botG = px[i01 + 1]! * oneMinusFx + px[i11 + 1]! * fx;
  const botB = px[i01 + 2]! * oneMinusFx + px[i11 + 2]! * fx;

  return {
    x: topR * oneMinusFy + botR * fy,
    y: topG * oneMinusFy + botG * fy,
    z: topB * oneMinusFy + botB * fy,
  };
}

/**
 * Refines a Court Lock homography so the projected court lines land on the lines visible in the
 * image. Direct port of `RallyIQ/Services/CourtLineRefiner.swift` and `training/court/refine_court.py`.
 */
export class CourtLineRefiner implements CourtFitRefining {
  static readonly radiiPx: readonly number[] = [12, 6, 3];
  static readonly stepPx = 0.5;
  static readonly spacingPx = 6.0;
  static readonly junctionWidthPx = 1.5;
  static readonly minContrast = 6.0;
  static readonly minSNR = 3.0;
  static readonly huberPx = 2.0;
  static readonly priorPx = 4.0;
  static readonly minSamplesPerLine = 5;
  static readonly maxLeaveOneOutShiftM = 0.05;
  static readonly maxShiftPx = 20.0;

  static readonly landmarksM: readonly Vec2[] = ALL_LANDMARKS.map((landmark) => {
    const m = SquashCourtGeometry.courtMeters(landmark)!;
    return { x: m.x, y: m.y };
  });

  refine(homography: CourtHomography, image: CourtLineImage): CourtLineRefinement {
    return CourtLineRefiner.refine(homography, image);
  }

  static refine(
    homography: CourtHomography,
    image: CourtLineImage,
    radii: readonly number[] = CourtLineRefiner.radiiPx
  ): CourtLineRefinement {
    const scale = Math.max(image.width, image.height) / 1920;
    const h0 = homography.courtToPixel.normalizedByLast();
    const prior = CourtLineRefiner.prior(h0, image);
    let current = h0;
    let samples = emptySamples();

    for (const radius of radii) {
      samples = CourtLineRefiner.measure(current, image, radius * scale);
      if (samples.points.length < 2 * CourtLineRefiner.minSamplesPerLine) {
        return {
          input: homography,
          homography,
          accepted: false,
          reason: `${samples.points.length} line samples`,
          samplesPerLine: {},
          leaveOneOutShiftM: {},
        };
      }
      const fitted = CourtLineRefiner.fit(current, stackSamples(samples, prior));
      if (!fitted) {
        return {
          input: homography,
          homography,
          accepted: false,
          reason: "refit failed",
          samplesPerLine: {},
          leaveOneOutShiftM: {},
        };
      }
      current = fitted;
    }

    const report = CourtLineRefiner.guardRefit(h0, current, samples, prior, image);
    return {
      ...report,
      input: homography,
      homography: report.accepted ? new CourtHomography(current) : homography,
    };
  }

  static measure(h: Matrix3, image: CourtLineImage, radius: number): LineSamples {
    const segments = new Map<string, [Vec2, Vec2]>();
    for (const line of CourtLineFeature.all) {
      const px = CourtLineRefiner.stations(h, line, image, 0, 2).pixels;
      if (px.length >= 2) {
        segments.set(line.name, [px[0]!, px[px.length - 1]!]);
      }
    }

    const imageScale = Math.max(image.width, image.height) / 1920;
    const samples = emptySamples();

    for (let index = 0; index < CourtLineFeature.measured.length; index++) {
      const line = CourtLineFeature.measured[index]!;
      const found = CourtLineRefiner.stations(
        h,
        line,
        image,
        radius + 16,
        CourtLineRefiner.spacingPx
      );
      if (found.pixels.length < 3 || !found.direction) continue;

      const normal: Vec2 = { x: -found.direction.y, y: found.direction.x };
      let widths =
        line.kind === "painted"
          ? CourtLineRefiner.stripeWidths(h, line, found.positions, normal)
          : new Array<number>(found.pixels.length).fill(
              CourtLineRefiner.junctionWidthPx * imageScale
            );

      let widest = 0;
      for (const w of widths) {
        if (w > widest) widest = w;
      }
      const reach = radius + widest / 2 + 1 + Math.max(2, widest / 2) + 1;
      const steps = Math.ceil(reach / CourtLineRefiner.stepPx);
      const offsets: number[] = [];
      for (let s = -steps; s <= steps; s++) {
        offsets.push(s * CourtLineRefiner.stepPx);
      }

      const keep = CourtLineRefiner.clearOfOtherLines(
        line,
        found.pixels,
        normal,
        offsets,
        segments,
        h
      );
      let keptCount = 0;
      for (const k of keep) {
        if (k) keptCount++;
      }
      if (keptCount < 3) continue;

      const pixels: Vec2[] = [];
      const keptWidths: number[] = [];
      for (let i = 0; i < keep.length; i++) {
        if (keep[i]) {
          pixels.push(found.pixels[i]!);
          keptWidths.push(widths[i]!);
        }
      }
      widths = keptWidths;

      const profiles: Vec3[][] = pixels.map((station) =>
        offsets.map((offset) =>
          bilinearSample(image, {
            x: station.x + offset * normal.x,
            y: station.y + offset * normal.y,
          })
        )
      );

      const centres = CourtLineRefiner.stripeCentres(profiles, widths, radius);
      for (let i = 0; i < pixels.length; i++) {
        const centre = centres[i];
        if (centre === null || centre === undefined) continue;
        const station = pixels[i]!;
        samples.points.push({
          x: station.x + centre * normal.x,
          y: station.y + centre * normal.y,
        });
        samples.lines.push(line.courtLine);
        samples.weights.push(1);
        samples.features.push(index);
      }
    }

    return samples;
  }

  static stripeCentres(
    profiles: readonly (readonly Vec3[])[],
    widths: readonly number[],
    radius: number
  ): (number | null)[] {
    const gap = roundToNearestOrEven(1.0 / CourtLineRefiner.stepPx);
    const reach = roundToNearestOrEven(radius / CourtLineRefiner.stepPx);

    return profiles.map((profile, idx) => {
      const width = widths[idx]!;
      const length = profile.length;
      const middle = Math.trunc(length / 2);
      const half = Math.max(
        1,
        roundToNearestOrEven(width / 2 / CourtLineRefiner.stepPx)
      );
      const band = Math.max(
        roundToNearestOrEven(2.0 / CourtLineRefiner.stepPx),
        half
      );

      const cumX = new Float64Array(length + 1);
      const cumY = new Float64Array(length + 1);
      const cumZ = new Float64Array(length + 1);
      for (let i = 0; i < length; i++) {
        const p = profile[i]!;
        cumX[i + 1] = cumX[i]! + p.x;
        cumY[i + 1] = cumY[i]! + p.y;
        cumZ[i + 1] = cumZ[i]! + p.z;
      }

      const mean = (loRaw: number, hiRaw: number): Vec3 => {
        const lo = Math.min(Math.max(loRaw, 0), length - 1);
        const hi = Math.min(Math.max(hiRaw, 0), length - 1);
        const inv = 1 / (hi - lo + 1);
        return {
          x: (cumX[hi + 1]! - cumX[lo]!) * inv,
          y: (cumY[hi + 1]! - cumY[lo]!) * inv,
          z: (cumZ[hi + 1]! - cumZ[lo]!) * inv,
        };
      };

      let best = middle - reach;
      let strength = -Infinity;
      for (let c = middle - reach; c <= middle + reach; c++) {
        const inside = mean(c - half, c + half);
        const leftMean = mean(c - half - gap - band, c - half - gap - 1);
        const rightMean = mean(c + half + gap + 1, c + half + gap + band);
        const toLeft: Vec3 = {
          x: inside.x - leftMean.x,
          y: inside.y - leftMean.y,
          z: inside.z - leftMean.z,
        };
        const toRight: Vec3 = {
          x: inside.x - rightMean.x,
          y: inside.y - rightMean.y,
          z: inside.z - rightMean.z,
        };
        const contrast =
          vec3Dot(toLeft, toRight) > 0
            ? Math.min(vec3Length(toLeft), vec3Length(toRight))
            : 0;
        if (contrast > strength) {
          strength = contrast;
          best = c;
        }
      }
      if (strength < CourtLineRefiner.minContrast) return null;

      const c = best;
      const l0 = c - half - gap - band;
      const l1 = c - half - gap - 1;
      const r0 = c + half + gap + 1;
      const r1 = c + half + gap + band;
      if (l0 < 0 || r1 >= length) return null;

      const leftCount = l1 - l0 + 1;
      const rightCount = r1 - r0 + 1;

      const meanLeft = mean(l0, l1);
      const meanRight = mean(r0, r1);

      const variance = (start: number, end: number, count: number, m: Vec3): number => {
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (let i = start; i <= end; i++) {
          const p = profile[i]!;
          const dx = p.x - m.x;
          const dy = p.y - m.y;
          const dz = p.z - m.z;
          sx += dx * dx;
          sy += dy * dy;
          sz += dz * dz;
        }
        return (sx + sy + sz) / count;
      };

      const noise = Math.sqrt(
        0.5 *
          (variance(l0, l1, leftCount, meanLeft) +
            variance(r0, r1, rightCount, meanRight))
      );
      if (strength < CourtLineRefiner.minSNR * noise) return null;

      const inside = mean(c - half, c + half);
      const colourRaw: Vec3 = {
        x: inside.x - (meanLeft.x + meanRight.x) / 2,
        y: inside.y - (meanLeft.y + meanRight.y) / 2,
        z: inside.z - (meanLeft.z + meanRight.z) / 2,
      };
      const colourLen = vec3Length(colourRaw);
      if (!(colourLen > 0)) return null;
      const colour: Vec3 = {
        x: colourRaw.x / colourLen,
        y: colourRaw.y / colourLen,
        z: colourRaw.z / colourLen,
      };

      const signal = new Float64Array(length);
      for (let i = 0; i < length; i++) {
        signal[i] = vec3Dot(profile[i]!, colour);
      }

      let peak = c - half - gap;
      for (let j = c - half - gap; j <= c + half + gap; j++) {
        if (signal[j]! > signal[peak]!) peak = j;
      }

      const leftLevel = (signal[peak]! + vec3Dot(meanLeft, colour)) / 2;
      const rightLevel = (signal[peak]! + vec3Dot(meanRight, colour)) / 2;

      let first = peak;
      while (first > l1 && signal[first - 1]! > leftLevel) {
        first -= 1;
      }
      let last = peak;
      while (last < r0 && signal[last + 1]! > rightLevel) {
        last += 1;
      }

      const rise =
        first -
        1 +
        (leftLevel - signal[first - 1]!) /
          Math.max(signal[first]! - signal[first - 1]!, 1e-9);
      const fall =
        last +
        (signal[last]! - rightLevel) /
          Math.max(signal[last]! - signal[last + 1]!, 1e-9);
      const centre = ((rise + fall) / 2 - middle) * CourtLineRefiner.stepPx;
      if (
        Math.abs(centre) > radius ||
        (fall - rise) * CourtLineRefiner.stepPx > 2.5 * width + 2.5
      ) {
        return null;
      }
      return centre;
    });
  }

  /**
   * Robust Levenberg-Marquardt refit: each point should lie on its court line, in image pixels.
   */
  static fit(h: Matrix3, samples: LineSamples): Matrix3 | null {
    const nPts = samples.points.length;
    if (nPts === 0) return null;

    const tImage = CourtLineRefiner.normalizer(samples.points);
    const width = SquashCourtGeometry.courtWidthM;
    const length = SquashCourtGeometry.courtLengthM;
    const tCourt = CourtLineRefiner.normalizer([
      { x: 0, y: 0 },
      { x: width, y: 0 },
      { x: width, y: length },
      { x: 0, y: length },
    ]);

    const p: Vec3[] = samples.points.map((pt) =>
      tImage.apply({ x: pt.x, y: pt.y, z: 1 })
    );
    const tCourtInverse = tCourt.inverse();
    const court: Vec3[] = samples.lines.map((line) => tCourtInverse.leftMultiply(line));
    const perPx = tImage.at(0, 0);

    const hInverse = h.inverseOrNull();
    const tImageInverse = tImage.inverseOrNull();
    if (!hInverse || !tImageInverse) return null;

    let g = tCourt.multiply(hInverse).multiply(tImageInverse);
    g = g.divide(g.frobenius);

    const computeResiduals = (
      mat: Matrix3
    ): { r: Float64Array; lines: Vec3[]; lengths: Float64Array } => {
      const r = new Float64Array(nPts);
      const lines = new Array<Vec3>(nPts);
      const lengths = new Float64Array(nPts);
      for (let i = 0; i < nPts; i++) {
        const line = mat.leftMultiply(court[i]!);
        const norm = Math.hypot(line.x, line.y);
        lines[i] = line;
        lengths[i] = norm;
        r[i] = vec3Dot(line, p[i]!) / norm;
      }
      return { r, lines, lengths };
    };

    const computeCost = (r: Float64Array, w: Float64Array): number => {
      let total = 0;
      for (let i = 0; i < nPts; i++) {
        const ri = r[i]!;
        total += w[i]! * ri * ri;
      }
      return total;
    };

    let state = computeResiduals(g);
    let damping = 1e-3;
    const w = new Float64Array(nPts);
    const a = new Float64Array(81);
    const gradient = new Float64Array(9);
    const jacobian = new Float64Array(9);
    const damped = new Float64Array(81);
    const negGrad = new Float64Array(9);

    for (let iter = 0; iter < 50; iter++) {
      for (let i = 0; i < nPts; i++) {
        const size = Math.abs(state.r[i]!) / perPx;
        w[i] =
          samples.weights[i]! *
          (size <= CourtLineRefiner.huberPx
            ? 1
            : CourtLineRefiner.huberPx / Math.max(size, 1e-12));
      }

      a.fill(0);
      gradient.fill(0);

      for (let n = 0; n < nPts; n++) {
        const lenN = state.lengths[n]!;
        const lineN = state.lines[n]!;
        const rN = state.r[n]!;
        const pN = p[n]!;
        const cN = court[n]!;

        const qx = pN.x - (rN * lineN.x) / lenN;
        const qy = pN.y - (rN * lineN.y) / lenN;
        const qz = pN.z;
        const invLen = 1 / lenN;

        jacobian[0] = cN.x * qx * invLen;
        jacobian[1] = cN.x * qy * invLen;
        jacobian[2] = cN.x * qz * invLen;
        jacobian[3] = cN.y * qx * invLen;
        jacobian[4] = cN.y * qy * invLen;
        jacobian[5] = cN.y * qz * invLen;
        jacobian[6] = cN.z * qx * invLen;
        jacobian[7] = cN.z * qy * invLen;
        jacobian[8] = cN.z * qz * invLen;

        const wN = w[n]!;
        for (let i = 0; i < 9; i++) {
          const wj = wN * jacobian[i]!;
          gradient[i] = gradient[i]! + wj * rN;
          const rowOff = 9 * i;
          for (let k = i; k < 9; k++) {
            a[rowOff + k] = a[rowOff + k]! + wj * jacobian[k]!;
          }
        }
      }
      for (let i = 0; i < 9; i++) {
        for (let k = 0; k < i; k++) {
          a[9 * i + k] = a[9 * k + i]!;
        }
      }

      const currentCost = computeCost(state.r, w);
      let stepMax = 0;

      while (true) {
        damped.set(a);
        for (let i = 0; i < 9; i++) {
          damped[9 * i + i] = damped[9 * i + i]! + damping * (a[9 * i + i]! + 1e-12);
          negGrad[i] = -gradient[i]!;
        }
        const solved = CourtLineRefiner.solve9(damped, negGrad);
        if (!solved) {
          damping = Infinity;
          break;
        }
        stepMax = 0;
        for (let i = 0; i < 9; i++) {
          const av = Math.abs(solved[i]!);
          if (av > stepMax) stepMax = av;
        }
        const gm = g.m;
        const trialRaw = new Matrix3([
          gm[0] + solved[0]!, gm[1] + solved[1]!, gm[2] + solved[2]!,
          gm[3] + solved[3]!, gm[4] + solved[4]!, gm[5] + solved[5]!,
          gm[6] + solved[6]!, gm[7] + solved[7]!, gm[8] + solved[8]!,
        ]);
        const trial = trialRaw.divide(trialRaw.frobenius);
        const next = computeResiduals(trial);
        if (computeCost(next.r, w) < currentCost) {
          g = trial;
          state = next;
          damping = Math.max(damping / 3, 1e-9);
          break;
        }
        damping *= 4;
        if (damping > 1e8) break;
      }

      if (damping > 1e8 || stepMax < 1e-10) break;
    }

    const refit = tCourtInverse.multiply(g).multiply(tImage).inverseOrNull();
    if (!refit) return null;
    return refit.normalizedByLast();
  }

  static guardRefit(
    h0: Matrix3,
    h: Matrix3,
    samples: LineSamples,
    prior: LineSamples,
    image: CourtLineImage
  ): CourtLineRefinement {
    const imageScale = Math.max(image.width, image.height) / 1920;
    const after = CourtLineRefiner.distances(h, samples);
    const counts = new Map<number, number>();
    for (let i = 0; i < samples.features.length; i++) {
      const feature = samples.features[i]!;
      if (Math.abs(after[i]!) <= 1.5 * imageScale) {
        counts.set(feature, (counts.get(feature) ?? 0) + 1);
      }
    }
    for (const feature of new Set(samples.features)) {
      if (!counts.has(feature)) counts.set(feature, 0);
    }

    const used: number[] = [];
    for (let i = 0; i < CourtLineFeature.measured.length; i++) {
      if ((counts.get(i) ?? 0) >= CourtLineRefiner.minSamplesPerLine) {
        used.push(i);
      }
    }

    const across = new Set<number>();
    const along = new Set<number>();
    for (const idx of used) {
      const feat = CourtLineFeature.measured[idx]!;
      if (feat.axis === "y") across.add(feat.value);
      else along.add(feat.value);
    }

    const before = CourtLineRefiner.median(
      CourtLineRefiner.distances(h0, samples).map(Math.abs)
    );
    const afterMedian = CourtLineRefiner.median(after.map(Math.abs));
    const leaveOneOut = CourtLineRefiner.leaveOneLineOut(h, samples, prior, used);
    const shift = CourtLineRefiner.largestLandmarkShift(h0, h, image) / imageScale;

    const samplesPerLine: Record<string, number> = {};
    for (const [k, v] of counts.entries()) {
      samplesPerLine[CourtLineFeature.measured[k]!.name] = v;
    }
    const leaveOneOutShiftM: Record<string, number> = {};
    for (const [k, v] of leaveOneOut.entries()) {
      leaveOneOutShiftM[CourtLineFeature.measured[k]!.name] = v;
    }

    let worstKey: number | null = null;
    let worstVal = -Infinity;
    for (const [k, v] of leaveOneOut.entries()) {
      if (v > worstVal) {
        worstVal = v;
        worstKey = k;
      }
    }

    let accepted = false;
    let reason = "ok";
    if (across.size < 2 || along.size < 2) {
      reason = `lines in both directions: ${across.size} across, ${along.size} along`;
    } else if (afterMedian >= before) {
      reason = "residual did not drop";
    } else if (
      worstKey !== null &&
      worstVal > CourtLineRefiner.maxLeaveOneOutShiftM
    ) {
      reason = `dropping ${CourtLineFeature.measured[worstKey]!.name} moves the floor ${(worstVal * 100).toFixed(1)} cm`;
    } else if (shift > CourtLineRefiner.maxShiftPx) {
      reason = `a landmark moved ${shift.toFixed(1)} px`;
    } else {
      accepted = true;
    }

    const h0Homog = new CourtHomography(h0);
    return {
      input: h0Homog,
      homography: h0Homog,
      accepted,
      reason,
      samplesPerLine,
      medianResidualBeforePx: before,
      medianResidualAfterPx: afterMedian,
      leaveOneOutShiftM,
      maxLandmarkShiftPx: shift,
    };
  }

  static leaveOneLineOut(
    h: Matrix3,
    samples: LineSamples,
    prior: LineSamples,
    used: readonly number[]
  ): Map<number, number> {
    const probes = CourtLineRefiner.landmarksM;
    const pixels = probes.map((m) => h.project(m));
    const moves = new Map<number, number>();
    for (const feature of used) {
      const refit = CourtLineRefiner.fit(
        h,
        stackSamples(dropFeature(samples, feature), prior)
      );
      const inverse = refit?.inverseOrNull() ?? null;
      if (!inverse) {
        moves.set(feature, Infinity);
        continue;
      }
      let total = 0;
      for (let i = 0; i < probes.length; i++) {
        total += vec2Distance(inverse.project(pixels[i]!), probes[i]!);
      }
      moves.set(feature, total / probes.length);
    }
    return moves;
  }

  static prior(h0: Matrix3, image: CourtLineImage): LineSamples {
    const sigma =
      (CourtLineRefiner.priorPx * Math.max(image.width, image.height)) / 1920;
    const weight = 1 / (sigma * sigma);
    const out = emptySamples();
    for (const m of CourtLineRefiner.landmarksM) {
      const v = h0.apply({ x: m.x, y: m.y, z: 1 });
      const p: Vec2 = { x: v.x / v.z, y: v.y / v.z };
      if (v.z > 0 && p.x >= 0 && p.x < image.width && p.y >= 0 && p.y < image.height) {
        for (const line of [
          CourtLineFeature.courtLineFor("x", m.x),
          CourtLineFeature.courtLineFor("y", m.y),
        ]) {
          out.points.push(p);
          out.lines.push(line);
          out.weights.push(weight);
          out.features.push(-1);
        }
      }
    }
    return out;
  }

  static stations(
    h: Matrix3,
    line: CourtLineFeature,
    image: CourtLineImage,
    margin: number,
    spacing: number
  ): { positions: number[]; pixels: Vec2[]; direction: Vec2 | null } {
    const w = image.width;
    const hgt = image.height;
    const positions: number[] = [];
    const pixels: Vec2[] = [];
    let last: Vec2 | null = null;

    for (let i = 0; i < 600; i++) {
      const s = line.start + ((line.end - line.start) * i) / 599;
      const m = line.courtPoint(s);
      const v = h.apply({ x: m.x, y: m.y, z: 1 });
      const px: Vec2 = { x: v.x / v.z, y: v.y / v.z };
      if (
        !(
          v.z > 0 &&
          px.x > margin &&
          px.x < w - 1 - margin &&
          px.y > margin &&
          px.y < hgt - 1 - margin
        )
      ) {
        continue;
      }
      if (last && vec2Distance(px, last) < spacing) continue;
      positions.push(s);
      pixels.push(px);
      last = px;
    }

    if (pixels.length < 2) {
      return { positions, pixels, direction: null };
    }
    const first = pixels[0]!;
    const end = pixels[pixels.length - 1]!;
    const dx = end.x - first.x;
    const dy = end.y - first.y;
    const len = Math.hypot(dx, dy);
    return {
      positions,
      pixels,
      direction: { x: dx / len, y: dy / len },
    };
  }

  static clearOfOtherLines(
    line: CourtLineFeature,
    pixels: readonly Vec2[],
    normal: Vec2,
    offsets: readonly number[],
    segments: ReadonlyMap<string, [Vec2, Vec2]>,
    h: Matrix3
  ): boolean[] {
    const coarse: number[] = [];
    for (let i = 0; i < offsets.length; i += 4) {
      coarse.push(offsets[i]!);
    }
    const keep = new Array<boolean>(pixels.length).fill(true);

    for (const other of CourtLineFeature.all) {
      if (
        other.name === line.name ||
        (other.axis === line.axis && other.value === line.value)
      ) {
        continue;
      }
      const seg = segments.get(other.name);
      if (!seg) continue;
      const [a, b] = seg;
      const clearance =
        other.kind === "painted"
          ? Math.max(
              0,
              ...CourtLineRefiner.stripeWidths(
                h,
                other,
                [(other.start + other.end) / 2],
                CourtLineRefiner.unitNormal({ x: b.x - a.x, y: b.y - a.y })
              )
            )
          : 2.0;

      const threshold = clearance / 2 + 4;
      for (let index = 0; index < pixels.length; index++) {
        if (!keep[index]) continue;
        const station = pixels[index]!;
        let minGap = Infinity;
        for (const off of coarse) {
          const dist = CourtLineRefiner.segmentDistance(
            { x: station.x + off * normal.x, y: station.y + off * normal.y },
            a,
            b
          );
          if (dist < minGap) minGap = dist;
        }
        if (!(minGap > threshold)) {
          keep[index] = false;
        }
      }
    }
    return keep;
  }

  static stripeWidths(
    h: Matrix3,
    line: CourtLineFeature,
    positions: readonly number[],
    normal: Vec2
  ): number[] {
    const half = SquashCourtGeometry.lineWidthM / 2;
    return positions.map((pos) => {
      const lo = h.project(line.courtPoint(pos, -half));
      const hi = h.project(line.courtPoint(pos, half));
      return Math.abs(vec2Dot({ x: hi.x - lo.x, y: hi.y - lo.y }, normal));
    });
  }

  static distances(h: Matrix3, samples: LineSamples): number[] {
    const inverse = h.inverseOrNull();
    if (!inverse) return samples.points.map(() => Infinity);
    const out = new Array<number>(samples.points.length);
    for (let i = 0; i < samples.points.length; i++) {
      const pt = samples.points[i]!;
      const imageLine = inverse.leftMultiply(samples.lines[i]!);
      out[i] =
        (imageLine.x * pt.x + imageLine.y * pt.y + imageLine.z) /
        Math.hypot(imageLine.x, imageLine.y);
    }
    return out;
  }

  static largestLandmarkShift(
    h0: Matrix3,
    h: Matrix3,
    image: CourtLineImage
  ): number {
    let largest: number | null = null;
    for (const m of CourtLineRefiner.landmarksM) {
      const before = h0.project(m);
      if (
        before.x >= 0 &&
        before.x < image.width &&
        before.y >= 0 &&
        before.y < image.height
      ) {
        const d = vec2Distance(h.project(m), before);
        largest = largest === null ? d : Math.max(largest, d);
      }
    }
    return largest ?? 0;
  }

  static normalizer(points: readonly Vec2[]): Matrix3 {
    const n = points.length;
    let cx = 0;
    let cy = 0;
    for (const pt of points) {
      cx += pt.x;
      cy += pt.y;
    }
    cx /= n;
    cy /= n;
    let spread = 0;
    for (const pt of points) {
      spread += Math.hypot(pt.x - cx, pt.y - cy);
    }
    spread /= n;
    const s = spread > 1e-9 ? Math.SQRT2 / spread : 1;
    return new Matrix3([
      s, 0, -s * cx,
      0, s, -s * cy,
      0, 0, 1,
    ]);
  }

  static unitNormal(d: Vec2): Vec2 {
    const len = vec2Length(d);
    return { x: -d.y / len, y: d.x / len };
  }

  static segmentDistance(point: Vec2, a: Vec2, b: Vec2): number {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const denom = Math.max(dx * dx + dy * dy, 1e-12);
    const t = Math.min(
      Math.max(((point.x - a.x) * dx + (point.y - a.y) * dy) / denom, 0),
      1
    );
    return Math.hypot(point.x - (a.x + t * dx), point.y - (a.y + t * dy));
  }

  static median(values: readonly number[]): number {
    if (values.length === 0) return NaN;
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.trunc(sorted.length / 2);
    return sorted.length % 2 === 0
      ? (sorted[mid - 1]! + sorted[mid]!) / 2
      : sorted[mid]!;
  }

  /** Solves a 9x9 row-major system by Gaussian elimination with partial pivoting. */
  static solve9(matrix: Float64Array, rhs: Float64Array): Float64Array | null {
    const a = new Float64Array(matrix);
    const b = new Float64Array(rhs);
    for (let col = 0; col < 9; col++) {
      let pivot = col;
      for (let row = col + 1; row < 9; row++) {
        if (Math.abs(a[9 * row + col]!) > Math.abs(a[9 * pivot + col]!)) {
          pivot = row;
        }
      }
      const pivotVal = a[9 * pivot + col]!;
      if (pivotVal === 0 || !Number.isFinite(pivotVal)) return null;
      if (pivot !== col) {
        for (let c = 0; c < 9; c++) {
          const tmp = a[9 * col + c]!;
          a[9 * col + c] = a[9 * pivot + c]!;
          a[9 * pivot + c] = tmp;
        }
        const tmpB = b[col]!;
        b[col] = b[pivot]!;
        b[pivot] = tmpB;
      }
      for (let row = col + 1; row < 9; row++) {
        const factor = a[9 * row + col]! / a[9 * col + col]!;
        if (factor === 0) continue;
        for (let c = col; c < 9; c++) {
          a[9 * row + c] = a[9 * row + c]! - factor * a[9 * col + c]!;
        }
        b[row] = b[row]! - factor * b[col]!;
      }
    }
    const x = new Float64Array(9);
    for (let row = 8; row >= 0; row--) {
      let total = b[row]!;
      for (let c = row + 1; c < 9; c++) {
        total -= a[9 * row + c]! * x[c]!;
      }
      const val = total / a[9 * row + row]!;
      if (!Number.isFinite(val)) return null;
      x[row] = val;
    }
    return x;
  }
}
