import type { CalibrationLandmark, CalibrationQuality, Size } from "../court";

export interface CourtLockSidecar {
  readonly landmarksPx: Record<CalibrationLandmark, [number, number]>;
  readonly inliers: readonly CalibrationLandmark[];
  readonly homography: readonly number[];
  readonly reprojectionErrorPx: number;
  readonly quality: CalibrationQuality;
  readonly lineRefinerAccepted: boolean;
  readonly lineRefinerReason: string | null;
  /** True when the fit was a held Court Lock under re-check at the moment it was written. */
  readonly recheckInProgress: boolean;
}

export interface RecordingSidecar {
  readonly version: 1;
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
}

export interface StoredRecordingSummary {
  readonly id: string;
  readonly videoFilename: string;
  readonly sidecarFilename: string;
  readonly mimeType: string;
  readonly videoBytes: number;
  readonly startedAt: string;
  readonly durationSeconds: number;
  readonly completed: boolean;
  readonly hasCourtLock: boolean;
  readonly storage: "opfs" | "memory";
  readonly sidecar: RecordingSidecar;
}

export interface StorageQuotaInfo {
  readonly quotaBytes: number | null;
  readonly usageBytes: number | null;
  readonly availableBytes: number | null;
  readonly isLowSpace: boolean;
}
