import * as ort from "onnxruntime-web/wasm";
import {
  type CameraFrame,
  CONTRACT_METADATA_KEY,
  type CourtKeypointDetecting,
  type CourtKeypointObservation,
  decodeHeatmaps,
  isContractCompatible,
  LANDMARKS_METADATA_KEY,
  letterboxToFloat32CHW,
  parseOnnxMetadataProps,
  validateOnnxModelContract,
} from "../court";

export interface OnnxDetectorLoadOptions {
  readonly modelBytes: Uint8Array;
  readonly ortWasmPath: string;
  readonly config?: {
    readonly contract?: string;
    readonly landmarks?: readonly string[];
    readonly version?: string;
    readonly input_size?: number;
  } | null;
  readonly minimumKeypointConfidence?: number;
}

interface TensorMetadataLike {
  readonly name?: string;
  readonly shape?: readonly (number | string)[];
}

/**
 * ONNX Runtime Web (WASM SIMD, single-threaded) court keypoint detector.
 * Validates model input/output names, shapes, and embedded `heatmap-v1` metadata on load,
 * mirroring `VisionCourtKeypointDetector` in `RallyIQ/Services/CourtKeypointDetector.swift`.
 */
export class OnnxCourtKeypointDetector implements CourtKeypointDetecting {
  private session: ort.InferenceSession | null;
  private readonly minimumKeypointConfidence: number;
  readonly modelInputSize: number;
  readonly modelVersion: string | null;
  readonly loadError: string | null;
  lastInferenceMs: number | null = null;

  private constructor(params: {
    session: ort.InferenceSession | null;
    modelInputSize: number;
    modelVersion: string | null;
    loadError: string | null;
    minimumKeypointConfidence: number;
  }) {
    this.session = params.session;
    this.modelInputSize = params.modelInputSize;
    this.modelVersion = params.modelVersion;
    this.loadError = params.loadError;
    this.minimumKeypointConfidence = params.minimumKeypointConfidence;
  }

  get isAvailable(): boolean {
    return this.session !== null;
  }

  static unavailable(reason: string): OnnxCourtKeypointDetector {
    return new OnnxCourtKeypointDetector({
      session: null,
      modelInputSize: 480,
      modelVersion: null,
      loadError: reason,
      minimumKeypointConfidence: 0.3,
    });
  }

  static async create(
    options: OnnxDetectorLoadOptions
  ): Promise<OnnxCourtKeypointDetector> {
    const minimumKeypointConfidence = options.minimumKeypointConfidence ?? 0.3;

    // Validate contract metadata embedded directly in the ONNX ModelProto.
    const onnxMeta = parseOnnxMetadataProps(options.modelBytes);
    if (
      !isContractCompatible(
        onnxMeta[CONTRACT_METADATA_KEY],
        onnxMeta[LANDMARKS_METADATA_KEY]
      )
    ) {
      return OnnxCourtKeypointDetector.unavailable(
        "Model metadata does not match the heatmap-v1 contract or landmark order."
      );
    }

    // If config.json was supplied alongside the model, verify it agrees as well.
    if (options.config) {
      const cfgLandmarks = Array.isArray(options.config.landmarks)
        ? options.config.landmarks.join(",")
        : null;
      if (!isContractCompatible(options.config.contract ?? null, cfgLandmarks)) {
        return OnnxCourtKeypointDetector.unavailable(
          "Model config.json does not match the heatmap-v1 contract."
        );
      }
    }

    // Configure single-threaded SIMD WASM served from the site's own origin.
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = options.ortWasmPath;

    let session: ort.InferenceSession;
    try {
      session = await ort.InferenceSession.create(options.modelBytes, {
        executionProviders: ["wasm"],
      });
    } catch (error) {
      return OnnxCourtKeypointDetector.unavailable(
        `Failed to initialize ONNX Runtime session: ${error instanceof Error ? error.message : String(error)}`
      );
    }

    const inputMeta = (session.inputMetadata as readonly TensorMetadataLike[])?.find(
      (m) => m.name === "image"
    );
    const outputMeta = (session.outputMetadata as readonly TensorMetadataLike[])?.find(
      (m) => m.name === "heatmaps"
    );

    const validatedInputSize = validateOnnxModelContract({
      inputNames: session.inputNames,
      outputNames: session.outputNames,
      inputShape: inputMeta?.shape,
      outputShape: outputMeta?.shape,
      metadata: onnxMeta,
    });

    if (validatedInputSize === null) {
      await session.release().catch(() => {});
      return OnnxCourtKeypointDetector.unavailable(
        "Model input/output names or tensor shapes do not match the heatmap-v1 contract."
      );
    }

    return new OnnxCourtKeypointDetector({
      session,
      modelInputSize: validatedInputSize,
      modelVersion: onnxMeta["version"] ?? options.config?.version ?? null,
      loadError: null,
      minimumKeypointConfidence,
    });
  }

  async detect(frame: CameraFrame): Promise<CourtKeypointObservation | null> {
    if (!this.session) {
      this.lastInferenceMs = null;
      return null;
    }

    const pixels = frame.rgba ?? frame.rgb;
    const channels: 3 | 4 = frame.rgba ? 4 : 3;
    if (!pixels) {
      this.lastInferenceMs = null;
      return null;
    }

    const { tensor: inputData, geometry } = letterboxToFloat32CHW(
      pixels,
      frame.width,
      frame.height,
      channels,
      this.modelInputSize
    );

    const inputTensor = new ort.Tensor("float32", inputData, [
      1,
      3,
      this.modelInputSize,
      this.modelInputSize,
    ]);

    const t0 = performance.now();
    let results: ort.InferenceSession.OnnxValueMapType;
    try {
      results = await this.session.run({ image: inputTensor });
    } finally {
      inputTensor.dispose();
    }
    this.lastInferenceMs = performance.now() - t0;

    const heatmapsTensor = results["heatmaps"];
    if (!heatmapsTensor) return null;

    try {
      const dims = heatmapsTensor.dims;
      const data = heatmapsTensor.data;
      let observation: CourtKeypointObservation | null = null;
      if (data instanceof Float32Array) {
        observation = decodeHeatmaps(
          { shape: dims, dataType: "float32", data },
          this.minimumKeypointConfidence,
          this.modelInputSize,
          geometry
        );
      } else if (data instanceof Float64Array) {
        observation = decodeHeatmaps(
          { shape: dims, dataType: "float64", data },
          this.minimumKeypointConfidence,
          this.modelInputSize,
          geometry
        );
      } else if (data instanceof Uint16Array) {
        observation = decodeHeatmaps(
          { shape: dims, dataType: "float16", data },
          this.minimumKeypointConfidence,
          this.modelInputSize,
          geometry
        );
      }
      return observation;
    } finally {
      heatmapsTensor.dispose();
    }
  }

  async dispose(): Promise<void> {
    const s = this.session;
    this.session = null;
    if (s) {
      await s.release().catch(() => {});
    }
  }
}
