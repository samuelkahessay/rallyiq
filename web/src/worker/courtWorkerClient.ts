import {
  type CourtCalibrationFit,
  CourtHomography,
  Matrix3,
} from "../court";
import type {
  CourtWorkerToMainMessage,
  MainToCourtWorkerMessage,
  SerializedLineRefinement,
} from "./protocol";

export interface CourtFeedUpdate {
  readonly stateKind: "idle" | "warmingUp" | "locked" | "rechecking" | "fallbackRequired";
  readonly framesSeen: number;
  readonly fit: CourtCalibrationFit | null;
  readonly isRecheckingHeldFit: boolean;
  readonly debugLine: string;
  readonly lineRefinement: SerializedLineRefinement | null;
  readonly trustWindowEnd: number | null;
  readonly inferenceMs: number | null;
  readonly totalMs: number;
}

export interface CourtWorkerStatus {
  readonly ready: boolean;
  readonly modelAvailable: boolean;
  readonly modelVersion: string | null;
  readonly inputSize: number | null;
  readonly error: string | null;
}

export interface InferenceStats {
  readonly sampleCount: number;
  readonly lastMs: number | null;
  readonly avgMs: number | null;
  readonly minMs: number | null;
  readonly maxMs: number | null;
}

/**
 * Main-thread coordinator for the dedicated Court Lock Web Worker.
 * Sends a full-resolution frame only when the worker is idle and not inside a locked trust window.
 */
export class CourtWorkerClient {
  private readonly worker: Worker;
  private busy = false;
  private ready = false;
  private trustWindowEnd: number | null = null;
  private inferenceSamples: number[] = [];

  private onReadyCb: ((status: CourtWorkerStatus) => void) | null = null;
  private onResultCb: ((update: CourtFeedUpdate, stats: InferenceStats) => void) | null =
    null;

  constructor(options: {
    onReady: (status: CourtWorkerStatus) => void;
    onResult: (update: CourtFeedUpdate, stats: InferenceStats) => void;
  }) {
    this.onReadyCb = options.onReady;
    this.onResultCb = options.onResult;
    this.worker = new Worker(new URL("./courtWorker.ts", import.meta.url), {
      type: "module",
    });

    this.worker.onmessage = (event: MessageEvent<CourtWorkerToMainMessage>) => {
      const msg = event.data;
      if (msg.type === "ready") {
        this.ready = true;
        this.onReadyCb?.({
          ready: true,
          modelAvailable: msg.modelAvailable,
          modelVersion: msg.modelVersion,
          inputSize: msg.inputSize,
          error: msg.error,
        });
      } else if (msg.type === "result") {
        this.busy = false;
        this.trustWindowEnd = msg.output.trustWindowEnd;
        if (msg.inferenceMs !== null) {
          this.inferenceSamples.push(msg.inferenceMs);
          if (this.inferenceSamples.length > 60) {
            this.inferenceSamples.shift();
          }
        }
        const fit = msg.output.fit ? deserializeFit(msg.output.fit) : null;
        this.onResultCb?.(
          {
            stateKind: msg.output.stateKind,
            framesSeen: msg.output.framesSeen,
            fit,
            isRecheckingHeldFit: msg.output.isRecheckingHeldFit,
            debugLine: msg.output.debugLine,
            lineRefinement: msg.output.lineRefinement,
            trustWindowEnd: msg.output.trustWindowEnd,
            inferenceMs: msg.inferenceMs,
            totalMs: msg.totalMs,
          },
          this.stats()
        );
      }
    };

    const base = new URL(import.meta.env.BASE_URL, window.location.origin);
    this.post({
      type: "init",
      modelUrl: new URL("models/model.onnx", base).href,
      configUrl: new URL("models/config.json", base).href,
      ortWasmPath: new URL("ort/", base).href,
    });
  }

  canAcceptFrame(timeSec: number): boolean {
    if (!this.ready || this.busy) return false;
    if (this.trustWindowEnd !== null && timeSec < this.trustWindowEnd) {
      return false;
    }
    return true;
  }

  sendFrame(rgbaBuffer: ArrayBuffer, width: number, height: number, timeSec: number): boolean {
    if (!this.canAcceptFrame(timeSec)) return false;
    this.busy = true;
    const msg: MainToCourtWorkerMessage = {
      type: "frame",
      rgbaBuffer,
      width,
      height,
      time: timeSec,
    };
    this.worker.postMessage(msg, [rgbaBuffer]);
    return true;
  }

  reset(): void {
    this.trustWindowEnd = null;
    this.post({ type: "reset" });
  }

  stats(): InferenceStats {
    const n = this.inferenceSamples.length;
    if (n === 0) {
      return { sampleCount: 0, lastMs: null, avgMs: null, minMs: null, maxMs: null };
    }
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (const v of this.inferenceSamples) {
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    return {
      sampleCount: n,
      lastMs: this.inferenceSamples[n - 1]!,
      avgMs: sum / n,
      minMs: min,
      maxMs: max,
    };
  }

  dispose(): void {
    this.onReadyCb = null;
    this.onResultCb = null;
    this.worker.terminate();
  }

  private post(message: MainToCourtWorkerMessage): void {
    this.worker.postMessage(message);
  }
}

function deserializeFit(raw: {
  readonly courtToPixel: readonly number[];
  readonly inliers: readonly import("../court").CalibrationLandmark[];
  readonly reprojectionErrorPx: number;
  readonly quality: import("../court").CalibrationQuality;
}): CourtCalibrationFit {
  const m = raw.courtToPixel;
  const mat = new Matrix3([
    m[0]!, m[1]!, m[2]!,
    m[3]!, m[4]!, m[5]!,
    m[6]!, m[7]!, m[8]!,
  ]);
  return {
    homography: new CourtHomography(mat),
    inliers: raw.inliers,
    reprojectionErrorPx: raw.reprojectionErrorPx,
    quality: raw.quality,
  };
}
