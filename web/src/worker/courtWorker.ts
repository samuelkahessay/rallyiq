/// <reference lib="webworker" />
import {
  CourtAutoCalibrationFeed,
  CourtLineRefiner,
  type CameraFrame,
} from "../court";
import { OnnxCourtKeypointDetector } from "./onnxCourtDetector";
import {
  type CourtWorkerToMainMessage,
  type MainToCourtWorkerMessage,
  serializeLineRefinement,
} from "./protocol";

const ctx = self as DedicatedWorkerGlobalScope;

let detector: OnnxCourtKeypointDetector | null = null;
let feed: CourtAutoCalibrationFeed | null = null;

function post(message: CourtWorkerToMainMessage): void {
  ctx.postMessage(message);
}

async function handleInit(
  modelUrl: string,
  configUrl: string,
  ortWasmPath: string
): Promise<void> {
  if (detector) {
    await detector.dispose();
    detector = null;
  }

  try {
    const [modelResp, configResp] = await Promise.all([
      fetch(modelUrl),
      fetch(configUrl).catch(() => null),
    ]);
    if (!modelResp.ok) {
      throw new Error(`Model download failed (HTTP ${modelResp.status})`);
    }
    const modelBytes = new Uint8Array(await modelResp.arrayBuffer());
    let config: {
      contract?: string;
      landmarks?: string[];
      version?: string;
      input_size?: number;
    } | null = null;
    if (configResp && configResp.ok) {
      config = await configResp.json();
    }

    detector = await OnnxCourtKeypointDetector.create({
      modelBytes,
      ortWasmPath,
      config,
    });
  } catch (error) {
    detector = OnnxCourtKeypointDetector.unavailable(
      error instanceof Error ? error.message : String(error)
    );
  }

  feed = new CourtAutoCalibrationFeed(
    detector,
    detector.isAvailable,
    {},
    new CourtLineRefiner()
  );

  post({
    type: "ready",
    modelAvailable: detector.isAvailable,
    modelVersion: detector.modelVersion,
    inputSize: detector.isAvailable ? detector.modelInputSize : null,
    error: detector.loadError,
  });
}

async function handleFrame(
  rgbaBuffer: ArrayBuffer,
  width: number,
  height: number,
  time: number
): Promise<void> {
  if (!feed || !detector) return;
  const t0 = performance.now();
  detector.lastInferenceMs = null;

  const frame: CameraFrame = {
    width,
    height,
    time,
    rgba: new Uint8ClampedArray(rgbaBuffer),
  };

  const output = await feed.process(frame, { width, height });
  const totalMs = performance.now() - t0;

  post({
    type: "result",
    output: {
      stateKind: output.state.kind,
      framesSeen: output.state.kind === "warmingUp" ? output.state.framesSeen : 0,
      fit: output.fit
        ? {
            courtToPixel: [...output.fit.homography.courtToPixel.m],
            inliers: [...output.fit.inliers],
            reprojectionErrorPx: output.fit.reprojectionErrorPx,
            quality: output.fit.quality,
          }
        : null,
      isRecheckingHeldFit: output.isRecheckingHeldFit,
      debugLine: output.debugLine,
      lineRefinement: serializeLineRefinement(output.lineRefinement),
      trustWindowEnd: output.trustWindowEnd,
    },
    inferenceMs: detector.lastInferenceMs,
    totalMs,
  });
}

ctx.onmessage = (event: MessageEvent<MainToCourtWorkerMessage>) => {
  const msg = event.data;
  if (msg.type === "init") {
    void handleInit(msg.modelUrl, msg.configUrl, msg.ortWasmPath);
  } else if (msg.type === "frame") {
    void handleFrame(msg.rgbaBuffer, msg.width, msg.height, msg.time);
  } else if (msg.type === "reset") {
    feed?.reset();
  }
};
