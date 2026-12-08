import {
  type CourtCalibrationFit,
  LANDMARK_ORDER,
  SquashCourtGeometry,
  type CalibrationLandmark,
  type Size,
} from "../court";
import type { SerializedLineRefinement } from "../worker/protocol";
import type { CourtLockSidecar, RecordingSidecar } from "./types";

export function buildCourtLockSidecar(
  fit: CourtCalibrationFit | null,
  isRecheckingHeldFit: boolean,
  lineRefinement: SerializedLineRefinement | null
): CourtLockSidecar | null {
  if (!fit) return null;

  const landmarksPx = {} as Record<CalibrationLandmark, [number, number]>;
  for (const landmark of LANDMARK_ORDER) {
    const meters = SquashCourtGeometry.courtMeters(landmark)!;
    const px = fit.homography.pixel(meters);
    landmarksPx[landmark] = [
      Math.round(px.x * 10) / 10,
      Math.round(px.y * 10) / 10,
    ];
  }

  return {
    landmarksPx,
    inliers: [...fit.inliers],
    homography: [...fit.homography.courtToPixel.m],
    reprojectionErrorPx: Math.round(fit.reprojectionErrorPx * 100) / 100,
    quality: fit.quality,
    lineRefinerAccepted: lineRefinement?.accepted ?? false,
    lineRefinerReason: lineRefinement?.reason ?? null,
    recheckInProgress: isRecheckingHeldFit,
  };
}

export function buildRecordingSidecar(params: {
  readonly id: string;
  readonly videoFilename: string;
  readonly mimeType: string;
  readonly videoBytes: number;
  readonly startedAt: string;
  readonly stoppedAt: string;
  readonly durationSeconds: number;
  readonly frameSize: Size;
  readonly modelVersion: string | null;
  readonly completed: boolean;
  readonly courtLock: CourtLockSidecar | null;
}): RecordingSidecar {
  return {
    version: 1,
    id: params.id,
    videoFilename: params.videoFilename,
    mimeType: params.mimeType,
    videoBytes: params.videoBytes,
    startedAt: params.startedAt,
    stoppedAt: params.stoppedAt,
    durationSeconds: Math.round(params.durationSeconds * 100) / 100,
    frameSize: params.frameSize,
    modelVersion: params.modelVersion,
    completed: params.completed,
    courtLock: params.courtLock,
  };
}

export function sidecarFilenameFor(videoFilename: string): string {
  const stem = videoFilename.replace(/\.[^.]+$/, "");
  return `${stem}.court-lock.json`;
}
