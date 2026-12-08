import {
  type CourtCalibrationFit,
  CourtHomography,
  CourtHomographySolver,
} from "./courtHomography";
import type { CourtKeypointDetecting } from "./courtKeypointDetector";
import { CourtLineFrames } from "./courtLineFrames";
import {
  type CourtFitRefining,
  type CourtLineRefinement,
  CourtLineRefiner,
} from "./courtLineRefiner";
import { SquashCourtGeometry } from "./squashCourtGeometry";
import {
  ALL_LANDMARKS,
  CalibrationData,
  type CalibrationLandmark,
  type CameraFrame,
  type CourtKeypointObservation,
  type CourtPoint,
  type Size,
  type Vec2,
} from "./types";

export type CourtCalibrationState =
  | { readonly kind: "idle" }
  | { readonly kind: "warmingUp"; readonly framesSeen: number }
  | { readonly kind: "locked"; readonly fit: CourtCalibrationFit }
  | { readonly kind: "rechecking"; readonly held: CourtCalibrationFit }
  | { readonly kind: "fallbackRequired" };

interface CourtLockInternal {
  readonly fit: CourtCalibrationFit;
  readonly network: CourtHomography;
}

export interface CalibratorDebug {
  readonly state: CourtCalibrationState;
  readonly rawKeypoints: number;
  readonly acceptedKeypoints: number;
  readonly medianLandmarks: number;
  readonly reprojErrorPx: number;
  readonly lineRefinement: CourtLineRefinement | null;
}

export interface CourtCalibratorConfiguration {
  readonly warmupFrames: number;
  readonly lockHoldFrames: number;
  readonly recheckInterval: number;
  readonly minimumKeypointConfidence: number;
  readonly recheckFailureFramesBeforeFallback: number;
  readonly recheckWarmupFrames: number;
  readonly initialFailureFramesBeforeFallback: number;
  readonly recheckAgreementTolerancePx: number;
  readonly recheckDivergenceFramesBeforeSwap: number;
  readonly minimumRecheckLandmarks: number;
  readonly temporalOutlierRejectionNormalized: number;
}

export const DEFAULT_CALIBRATOR_CONFIGURATION: CourtCalibratorConfiguration = {
  warmupFrames: 30,
  lockHoldFrames: 5,
  recheckInterval: 5,
  minimumKeypointConfidence: 0.5,
  recheckFailureFramesBeforeFallback: 15,
  recheckWarmupFrames: 10,
  initialFailureFramesBeforeFallback: 15,
  recheckAgreementTolerancePx: 40,
  recheckDivergenceFramesBeforeSwap: 3,
  minimumRecheckLandmarks: CalibrationData.minimumDegradedVisibleLandmarks,
  temporalOutlierRejectionNormalized: 0.2,
};

/**
 * Floor points where two fits are compared: a 5 x 9 grid over the whole court, in metres.
 * Matches `CourtCalibrator.divergenceGridM` in Swift and `DIVERGENCE_GRID_M` in Python.
 */
const DIVERGENCE_GRID_M: readonly Vec2[] = (() => {
  const pts: Vec2[] = [];
  for (let i = 0; i < 5; i++) {
    for (let j = 0; j < 9; j++) {
      pts.push({
        x: (SquashCourtGeometry.courtWidthM * i) / 4,
        y: (SquashCourtGeometry.courtLengthM * j) / 8,
      });
    }
  }
  return pts;
})();

/**
 * Drives automatic Court Lock from on-device keypoints: converge once and lock, then
 * halt detection until the periodic re-check interval.
 * Direct port of `RallyIQ/Services/CourtCalibrator.swift`.
 */
export class CourtCalibrator {
  private readonly detector: CourtKeypointDetecting;
  private readonly refiner: CourtFitRefining;
  private readonly configuration: CourtCalibratorConfiguration;

  private lineFrames = new CourtLineFrames();
  private lastLineRefinement: CourtLineRefinement | null = null;

  private samplesX = new Map<CalibrationLandmark, number[]>();
  private samplesY = new Map<CalibrationLandmark, number[]>();
  private framesSeen = 0;
  private consecutiveGoodFits = 0;
  private state: CourtCalibrationState = { kind: "idle" };
  private lockedAt = 0;
  private lock: CourtLockInternal | null = null;
  private isRechecking = false;
  private consecutiveOcclusionFrames = 0;
  private consecutiveDivergentFits = 0;
  private consecutiveInitialFailures = 0;

  private readonly temporalOutlierMinSamples = 8;
  private readonly maxSamplesPerLandmark = 120;

  private lastRawKeypoints = 0;
  private lastAcceptedKeypoints = 0;
  private lastMedianLandmarks = 0;
  private lastReprojErrorPx = -1;

  constructor(
    detector: CourtKeypointDetecting,
    refiner: CourtFitRefining = new CourtLineRefiner(),
    configuration: Partial<CourtCalibratorConfiguration> = {}
  ) {
    this.detector = detector;
    this.refiner = refiner;
    this.configuration = {
      ...DEFAULT_CALIBRATOR_CONFIGURATION,
      ...configuration,
    };
  }

  currentState(): CourtCalibrationState {
    return this.state;
  }

  /**
   * When locked and not currently rechecking, returns the timestamp until which
   * detection will be skipped. Lets the main thread skip redundant frame captures
   * during the trust window without altering state-machine semantics.
   */
  trustWindowEnd(): number | null {
    if (this.lock !== null && !this.isRechecking) {
      return this.lockedAt + this.configuration.recheckInterval;
    }
    return null;
  }

  reset(): void {
    this.clearAccumulation();
    this.lock = null;
    this.isRechecking = false;
    this.consecutiveInitialFailures = 0;
    this.lockedAt = 0;
    this.state = { kind: "idle" };
    this.lastRawKeypoints = 0;
    this.lastAcceptedKeypoints = 0;
    this.lastMedianLandmarks = 0;
    this.lastReprojErrorPx = -1;
    this.lastLineRefinement = null;
  }

  debugSnapshot(): CalibratorDebug {
    return {
      state: this.state,
      rawKeypoints: this.lastRawKeypoints,
      acceptedKeypoints: this.lastAcceptedKeypoints,
      medianLandmarks: this.lastMedianLandmarks,
      reprojErrorPx: this.lastReprojErrorPx,
      lineRefinement: this.lastLineRefinement,
    };
  }

  async ingest(frame: CameraFrame, sourceSize: Size): Promise<CourtCalibrationState> {
    if (this.lock !== null && !this.isRechecking) {
      if (frame.time - this.lockedAt < this.configuration.recheckInterval) {
        return this.state;
      }
      this.clearAccumulation();
      this.isRechecking = true;
    }

    let observation: CourtKeypointObservation | null = null;
    try {
      observation = await this.detector.detect(frame);
    } catch {
      observation = null;
    }

    this.accumulate(observation);
    this.framesSeen += 1;
    this.lineFrames.offer(frame);

    if (this.lock !== null) {
      return this.recheck(this.lock, frame, sourceSize);
    }
    return this.initialConverge(frame, sourceSize);
  }

  private initialConverge(frame: CameraFrame, sourceSize: Size): CourtCalibrationState {
    if (this.framesSeen < this.configuration.warmupFrames) {
      this.state = { kind: "warmingUp", framesSeen: this.framesSeen };
      return this.state;
    }
    const fit = this.lockableFit(sourceSize);
    if (!fit) {
      this.lastReprojErrorPx = -1;
      this.consecutiveGoodFits = 0;
      this.consecutiveInitialFailures += 1;
      this.state =
        this.consecutiveInitialFailures >=
        this.configuration.initialFailureFramesBeforeFallback
          ? { kind: "fallbackRequired" }
          : { kind: "warmingUp", framesSeen: this.framesSeen };
      return this.state;
    }

    this.lastReprojErrorPx = fit.reprojectionErrorPx;
    this.consecutiveInitialFailures = 0;
    this.consecutiveGoodFits += 1;
    if (this.consecutiveGoodFits >= this.configuration.lockHoldFrames) {
      this.takeLock(fit, frame.time, sourceSize);
    } else {
      this.state = { kind: "warmingUp", framesSeen: this.framesSeen };
    }
    return this.state;
  }

  private recheck(
    lock: CourtLockInternal,
    frame: CameraFrame,
    sourceSize: Size
  ): CourtCalibrationState {
    const held = lock.fit;
    if (this.framesSeen < this.configuration.recheckWarmupFrames) {
      this.state = { kind: "locked", fit: held };
      return this.state;
    }

    const medianPx = this.medians(sourceSize);
    const medianCount = Object.keys(medianPx).length;
    this.lastMedianLandmarks = medianCount;

    if (medianCount < this.configuration.minimumRecheckLandmarks) {
      return this.handleRecheckOcclusion(held);
    }
    const candidate = this.lockableFit(sourceSize);
    if (!candidate) {
      return this.handleRecheckOcclusion(held);
    }

    const divergence = CourtCalibrator.inViewDivergencePx(
      candidate.homography,
      lock.network,
      sourceSize
    );
    this.lastReprojErrorPx = candidate.reprojectionErrorPx;
    this.consecutiveOcclusionFrames = 0;

    if (divergence <= this.configuration.recheckAgreementTolerancePx) {
      this.consecutiveDivergentFits = 0;
      this.lockedAt = frame.time;
      this.isRechecking = false;
      this.clearAccumulation();
      this.state = { kind: "locked", fit: held };
      return this.state;
    }

    this.consecutiveDivergentFits += 1;
    if (
      this.consecutiveDivergentFits >=
      this.configuration.recheckDivergenceFramesBeforeSwap
    ) {
      this.takeLock(candidate, frame.time, sourceSize);
      this.clearAccumulation();
    } else {
      this.state = { kind: "rechecking", held };
    }
    return this.state;
  }

  private handleRecheckOcclusion(held: CourtCalibrationFit): CourtCalibrationState {
    this.lastReprojErrorPx = -1;
    this.consecutiveDivergentFits = 0;
    this.consecutiveOcclusionFrames += 1;
    if (
      this.consecutiveOcclusionFrames >=
      this.configuration.recheckFailureFramesBeforeFallback
    ) {
      this.lock = null;
      this.isRechecking = false;
      this.state = { kind: "fallbackRequired" };
      return this.state;
    }
    this.state = { kind: "rechecking", held };
    return this.state;
  }

  private lockableFit(sourceSize: Size): CourtCalibrationFit | null {
    const medianPx = this.medians(sourceSize);
    this.lastMedianLandmarks = Object.keys(medianPx).length;
    const fit = CourtHomographySolver.fit(medianPx);
    if (!fit || fit.quality !== "full") return null;

    const inlierPx: Partial<Record<CalibrationLandmark, CourtPoint>> = {};
    for (const landmark of fit.inliers) {
      const pt = medianPx[landmark];
      if (pt) inlierPx[landmark] = pt;
    }
    if (
      !CourtLandmarkPlausibility.isPlausible(inlierPx, sourceSize) ||
      !fit.homography.projectsPlausibleCourt()
    ) {
      return null;
    }
    return fit;
  }

  private takeLock(network: CourtCalibrationFit, time: number, sourceSize: Size): void {
    const fit = this.refinedLock(network, sourceSize);
    this.lock = { fit, network: network.homography };
    this.lockedAt = time;
    this.isRechecking = false;
    this.state = { kind: "locked", fit };
  }

  private refinedLock(
    fit: CourtCalibrationFit,
    sourceSize: Size
  ): CourtCalibrationFit {
    const frameCount = this.lineFrames.count;
    const median = this.lineFrames.median();
    this.lineFrames.removeAll();
    if (
      !median ||
      median.width !== Math.trunc(sourceSize.width) ||
      median.height !== Math.trunc(sourceSize.height)
    ) {
      this.lastLineRefinement = {
        input: fit.homography,
        homography: fit.homography,
        accepted: false,
        reason:
          median === null
            ? `${frameCount} frames`
            : "frame size differs from the fit's",
        samplesPerLine: {},
        leaveOneOutShiftM: {},
      };
      return fit;
    }
    const refinement = this.refiner.refine(fit.homography, median);
    this.lastLineRefinement = refinement;
    return {
      ...fit,
      homography: refinement.homography,
    };
  }

  static inViewDivergencePx(
    candidate: CourtHomography,
    held: CourtHomography,
    sourceSize: Size
  ): number {
    const { width, height } = sourceSize;
    let largest: number | null = null;
    for (const point of DIVERGENCE_GRID_M) {
      const ph = held.pixel(point);
      if (ph.x < 0 || ph.x > width || ph.y < 0 || ph.y > height) continue;
      const pc = candidate.pixel(point);
      const dist = Math.hypot(pc.x - ph.x, pc.y - ph.y);
      largest = largest === null ? dist : Math.max(largest, dist);
    }
    return largest ?? Infinity;
  }

  private accumulate(observation: CourtKeypointObservation | null): void {
    const entries = observation
      ? (Object.entries(observation.keypoints) as Array<
          [CalibrationLandmark, { position: { x: number; y: number }; confidence: number }]
        >)
      : [];
    this.lastRawKeypoints = entries.length;
    if (!observation) {
      this.lastAcceptedKeypoints = 0;
      return;
    }

    let accepted = 0;
    for (const [landmark, keypoint] of entries) {
      if (keypoint.confidence < this.configuration.minimumKeypointConfidence) {
        continue;
      }
      accepted++;
      let xs = this.samplesX.get(landmark);
      let ys = this.samplesY.get(landmark);
      if (!xs || !ys) {
        xs = [];
        ys = [];
        this.samplesX.set(landmark, xs);
        this.samplesY.set(landmark, ys);
      }

      if (
        this.configuration.temporalOutlierRejectionNormalized > 0 &&
        xs.length >= this.temporalOutlierMinSamples
      ) {
        const dx = keypoint.position.x - CourtCalibrator.median(xs);
        const dy = keypoint.position.y - CourtCalibrator.median(ys);
        if (Math.hypot(dx, dy) > this.configuration.temporalOutlierRejectionNormalized) {
          continue;
        }
      }

      xs.push(keypoint.position.x);
      ys.push(keypoint.position.y);
      if (xs.length > this.maxSamplesPerLandmark) {
        xs.splice(0, xs.length - this.maxSamplesPerLandmark);
      }
      if (ys.length > this.maxSamplesPerLandmark) {
        ys.splice(0, ys.length - this.maxSamplesPerLandmark);
      }
    }
    this.lastAcceptedKeypoints = accepted;
  }

  private medians(sourceSize: Size): Partial<Record<CalibrationLandmark, CourtPoint>> {
    const out: Partial<Record<CalibrationLandmark, CourtPoint>> = {};
    for (const landmark of ALL_LANDMARKS) {
      const xs = this.samplesX.get(landmark);
      const ys = this.samplesY.get(landmark);
      if (!xs || !ys || xs.length === 0 || ys.length === 0) continue;
      out[landmark] = {
        x: CourtCalibrator.median(xs) * sourceSize.width,
        y: CourtCalibrator.median(ys) * sourceSize.height,
      };
    }
    return out;
  }

  private static median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.trunc(sorted.length / 2);
    if (sorted.length % 2 === 0) {
      return (sorted[mid - 1]! + sorted[mid]!) / 2;
    }
    return sorted[mid]!;
  }

  private clearAccumulation(): void {
    this.samplesX.clear();
    this.samplesY.clear();
    this.framesSeen = 0;
    this.consecutiveGoodFits = 0;
    this.consecutiveOcclusionFrames = 0;
    this.consecutiveDivergentFits = 0;
    this.lineFrames.removeAll();
  }
}

/**
 * Conservative guardrail for the auto detector: requires the observed landmark cloud
 * to look like a visible squash floor from a behind-glass view.
 * Direct port of `CourtLandmarkPlausibility` in `RallyIQ/Services/CourtCalibrator.swift`.
 */
export const CourtLandmarkPlausibility = {
  isPlausible(
    landmarksPx: Partial<Record<CalibrationLandmark, CourtPoint>>,
    sourceSize: Size
  ): boolean {
    const points = Object.values(landmarksPx).filter(
      (pt): pt is CourtPoint => pt !== undefined
    );
    if (points.length < CalibrationData.minimumDegradedVisibleLandmarks) {
      return false;
    }
    if (!CourtLandmarkPlausibility.hasEnoughImageSpread(points, sourceSize)) {
      return false;
    }
    if (!CourtLandmarkPlausibility.orderedLeftToRight(landmarksPx)) {
      return false;
    }
    if (!CourtLandmarkPlausibility.orderedFrontToBack(landmarksPx, sourceSize)) {
      return false;
    }
    return true;
  },

  hasEnoughImageSpread(points: readonly CourtPoint[], sourceSize: Size): boolean {
    if (points.length === 0) return false;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of points) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const minWidth = Math.min(Math.max(sourceSize.width * 0.18, 120), 360);
    const minHeight = Math.min(Math.max(sourceSize.height * 0.1, 80), 180);
    return maxX - minX >= minWidth && maxY - minY >= minHeight;
  },

  orderedLeftToRight(
    landmarksPx: Partial<Record<CalibrationLandmark, CourtPoint>>
  ): boolean {
    return (
      CourtLandmarkPlausibility.ordered(landmarksPx, ["front_left", "front_right"]) &&
      CourtLandmarkPlausibility.ordered(landmarksPx, [
        "short_left_wall",
        "short_left_outer",
        "t_point",
        "short_right_outer",
        "short_right_wall",
      ]) &&
      CourtLandmarkPlausibility.ordered(landmarksPx, [
        "service_left_rear",
        "service_center_rear",
        "service_right_rear",
      ])
    );
  },

  orderedFrontToBack(
    landmarksPx: Partial<Record<CalibrationLandmark, CourtPoint>>,
    sourceSize: Size
  ): boolean {
    const frontY = CourtLandmarkPlausibility.averageY(landmarksPx, [
      "front_left",
      "front_right",
    ]);
    const shortY = CourtLandmarkPlausibility.averageY(landmarksPx, [
      "short_left_wall",
      "short_left_outer",
      "t_point",
      "short_right_outer",
      "short_right_wall",
    ]);
    const serviceY = CourtLandmarkPlausibility.averageY(landmarksPx, [
      "service_left_rear",
      "service_center_rear",
      "service_right_rear",
    ]);
    if (frontY === null || shortY === null || serviceY === null) {
      return true;
    }
    const tolerance = Math.max(sourceSize.height * 0.03, 12);
    return frontY < shortY + tolerance && shortY < serviceY + tolerance;
  },

  ordered(
    landmarksPx: Partial<Record<CalibrationLandmark, CourtPoint>>,
    landmarks: readonly CalibrationLandmark[]
  ): boolean {
    const visible: number[] = [];
    for (const landmark of landmarks) {
      const pt = landmarksPx[landmark];
      if (pt) visible.push(pt.x);
    }
    if (visible.length < 2) return true;
    for (let i = 1; i < visible.length; i++) {
      if (visible[i - 1]! >= visible[i]!) return false;
    }
    return true;
  },

  averageY(
    landmarksPx: Partial<Record<CalibrationLandmark, CourtPoint>>,
    landmarks: readonly CalibrationLandmark[]
  ): number | null {
    const values: number[] = [];
    for (const landmark of landmarks) {
      const pt = landmarksPx[landmark];
      if (pt) values.push(pt.y);
    }
    if (values.length < 2) return null;
    let sum = 0;
    for (const v of values) sum += v;
    return sum / values.length;
  },
} as const;
