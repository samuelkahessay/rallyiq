import type {
  CalibrationLandmark,
  CalibrationQuality,
  CourtLineRefinement,
} from "../court";

export interface SerializedFit {
  readonly courtToPixel: readonly number[];
  readonly inliers: readonly CalibrationLandmark[];
  readonly reprojectionErrorPx: number;
  readonly quality: CalibrationQuality;
}

export interface SerializedLineRefinement {
  readonly accepted: boolean;
  readonly reason: string;
  readonly medianResidualBeforePx?: number;
  readonly medianResidualAfterPx?: number;
  readonly maxLandmarkShiftPx?: number;
}

export interface SerializedFeedOutput {
  readonly stateKind: "idle" | "warmingUp" | "locked" | "rechecking" | "fallbackRequired";
  readonly framesSeen: number;
  readonly fit: SerializedFit | null;
  readonly isRecheckingHeldFit: boolean;
  readonly debugLine: string;
  readonly lineRefinement: SerializedLineRefinement | null;
  readonly trustWindowEnd: number | null;
}

export interface InitWorkerMessage {
  readonly type: "init";
  readonly modelUrl: string;
  readonly configUrl: string;
  readonly ortWasmPath: string;
}

export interface FrameWorkerMessage {
  readonly type: "frame";
  readonly rgbaBuffer: ArrayBuffer;
  readonly width: number;
  readonly height: number;
  readonly time: number;
}

export interface ResetWorkerMessage {
  readonly type: "reset";
}

export type MainToCourtWorkerMessage =
  | InitWorkerMessage
  | FrameWorkerMessage
  | ResetWorkerMessage;

export interface WorkerReadyMessage {
  readonly type: "ready";
  readonly modelAvailable: boolean;
  readonly modelVersion: string | null;
  readonly inputSize: number | null;
  readonly error: string | null;
}

export interface WorkerResultMessage {
  readonly type: "result";
  readonly output: SerializedFeedOutput;
  readonly inferenceMs: number | null;
  readonly totalMs: number;
}

export type CourtWorkerToMainMessage = WorkerReadyMessage | WorkerResultMessage;

export function serializeLineRefinement(
  refinement: CourtLineRefinement | null
): SerializedLineRefinement | null {
  if (!refinement) return null;
  return {
    accepted: refinement.accepted,
    reason: refinement.reason,
    medianResidualBeforePx: refinement.medianResidualBeforePx,
    medianResidualAfterPx: refinement.medianResidualAfterPx,
    maxLandmarkShiftPx: refinement.maxLandmarkShiftPx,
  };
}
