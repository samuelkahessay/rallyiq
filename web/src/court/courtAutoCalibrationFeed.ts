import {
  type CalibratorDebug,
  type CourtCalibrationState,
  CourtCalibrator,
  type CourtCalibratorConfiguration,
} from "./courtCalibrator";
import type { CourtCalibrationFit } from "./courtHomography";
import type { CourtKeypointDetecting } from "./courtKeypointDetector";
import { type CourtFitRefining, type CourtLineRefinement, CourtLineRefiner } from "./courtLineRefiner";
import type { CameraFrame, Size } from "./types";

export interface CourtAutoCalibrationFeedOutput {
  readonly state: CourtCalibrationState;
  /**
   * The fit to DRAW. During a re-check this is the held (possibly stale) fit so the overlay
   * does not flicker while the calibrator re-verifies.
   */
  readonly fit: CourtCalibrationFit | null;
  /**
   * True while `fit` is a held lock under re-verification.
   */
  readonly isRecheckingHeldFit: boolean;
  readonly debugLine: string;
  readonly lineRefinement: CourtLineRefinement | null;
  readonly trustWindowEnd: number | null;
}

/**
 * Wraps `CourtCalibrator` and produces the UI-facing feed output.
 * Direct port of `RallyIQ/Services/CourtAutoCalibrationFeed.swift`.
 */
export class CourtAutoCalibrationFeed {
  private readonly calibrator: CourtCalibrator;
  private readonly modelAvailable: boolean;

  constructor(
    detector: CourtKeypointDetecting,
    modelAvailable: boolean,
    configuration: Partial<CourtCalibratorConfiguration> = {},
    refiner: CourtFitRefining = new CourtLineRefiner()
  ) {
    this.calibrator = new CourtCalibrator(detector, refiner, configuration);
    this.modelAvailable = modelAvailable;
  }

  reset(): void {
    this.calibrator.reset();
  }

  async process(
    frame: CameraFrame,
    sourceSize: Size = { width: frame.width, height: frame.height }
  ): Promise<CourtAutoCalibrationFeedOutput> {
    const state = await this.calibrator.ingest(frame, sourceSize);
    const snapshot = this.calibrator.debugSnapshot();

    let fit: CourtCalibrationFit | null = null;
    let isRecheckingHeldFit = false;
    switch (state.kind) {
      case "locked":
        fit = state.fit;
        break;
      case "rechecking":
        fit = state.held;
        isRecheckingHeldFit = true;
        break;
      case "idle":
      case "warmingUp":
      case "fallbackRequired":
        fit = null;
        break;
    }

    return {
      state,
      fit,
      isRecheckingHeldFit,
      debugLine: CourtAutoCalibrationFeed.debugLine(
        this.modelAvailable,
        sourceSize,
        snapshot
      ),
      lineRefinement: snapshot.lineRefinement,
      trustWindowEnd: this.calibrator.trustWindowEnd(),
    };
  }

  static debugLine(
    modelAvailable: boolean,
    frameSize: Size,
    snapshot: CalibratorDebug
  ): string {
    let stateText: string;
    switch (snapshot.state.kind) {
      case "idle":
        stateText = "idle";
        break;
      case "warmingUp":
        stateText = `warm${snapshot.state.framesSeen}`;
        break;
      case "locked":
        stateText = `LOCK(${snapshot.state.fit.quality})`;
        break;
      case "rechecking":
        stateText = `RECHECK(${snapshot.state.held.quality})`;
        break;
      case "fallbackRequired":
        stateText = "fallback";
        break;
    }
    const err =
      snapshot.reprojErrorPx >= 0 ? snapshot.reprojErrorPx.toFixed(0) : "-";
    const lines = snapshot.lineRefinement
      ? snapshot.lineRefinement.accepted
        ? " lines:ok"
        : " lines:no"
      : "";
    return (
      `model:${modelAvailable ? "ON" : "OFF"} ` +
      `${Math.trunc(frameSize.width)}x${Math.trunc(frameSize.height)} ` +
      `kp:${snapshot.acceptedKeypoints}/${snapshot.rawKeypoints} ` +
      `med:${snapshot.medianLandmarks} err:${err} ${stateText}${lines}`
    );
  }
}
