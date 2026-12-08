import type { Size } from "../court";
import type { RecordingStore } from "./recordingStore";
import { buildRecordingSidecar } from "./sidecar";
import type { CourtLockSidecar, StoredRecordingSummary } from "./types";

const TIMESLICE_MS = 2000;
// About 1 MB per second: a 45-minute match is roughly 2.7 GB.
const VIDEO_BITS_PER_SECOND = 8_000_000;
const AUDIO_BITS_PER_SECOND = 128_000;

export interface SelectedMimeType {
  readonly mimeType: string;
  readonly ext: "mp4" | "webm";
}

const MIME_CANDIDATES: readonly SelectedMimeType[] = [
  { mimeType: "video/mp4;codecs=avc1.42E01E,mp4a.40.2", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1,mp4a.40.2", ext: "mp4" },
  { mimeType: "video/mp4;codecs=h264,aac", ext: "mp4" },
  { mimeType: "video/mp4", ext: "mp4" },
  { mimeType: "video/webm;codecs=vp9,opus", ext: "webm" },
  { mimeType: "video/webm;codecs=vp8,opus", ext: "webm" },
  { mimeType: "video/webm;codecs=vp9", ext: "webm" },
  { mimeType: "video/webm;codecs=vp8", ext: "webm" },
  { mimeType: "video/webm", ext: "webm" },
];

export function selectSupportedMimeType(): SelectedMimeType {
  if (typeof MediaRecorder !== "undefined" && typeof MediaRecorder.isTypeSupported === "function") {
    for (const candidate of MIME_CANDIDATES) {
      if (MediaRecorder.isTypeSupported(candidate.mimeType)) {
        return candidate;
      }
    }
  }
  return { mimeType: "", ext: "webm" };
}

function makeRecordingId(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp =
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
  const rand = Math.random().toString(36).slice(2, 6);
  return `rallyiq-${stamp}-${rand}`;
}

export interface StartRecordingOptions {
  readonly stream: MediaStream;
  readonly store: RecordingStore;
  readonly frameSize: Size;
  readonly modelVersion: string | null;
  readonly getCourtLock: () => CourtLockSidecar | null;
  readonly onError: (message: string) => void;
  readonly onAutoFinalized: (summary: StoredRecordingSummary, reason: string) => void;
}

/**
 * Streams MediaRecorder timeslices directly into `RecordingStore` (OPFS or memory fallback)
 * so chunks do not accumulate in RAM during a 45-minute match, and finalizes safely if the
 * page is hidden or the camera track ends mid-recording.
 */
export class MatchRecorder {
  private readonly recorder: MediaRecorder;
  private readonly store: RecordingStore;
  private readonly id: string;
  private readonly videoFilename: string;
  private readonly mimeType: string;
  private readonly startedAt: string;
  private readonly startPerfMs: number;
  private readonly frameSize: Size;
  private readonly modelVersion: string | null;
  private readonly getCourtLock: () => CourtLockSidecar | null;

  private writeQueue: Promise<void> = Promise.resolve();
  private bytesWritten = 0;
  private stopPromise: Promise<StoredRecordingSummary> | null = null;
  private finalized = false;
  private cleanupListeners: (() => void) | null = null;

  private constructor(params: {
    recorder: MediaRecorder;
    store: RecordingStore;
    id: string;
    videoFilename: string;
    mimeType: string;
    startedAt: string;
    frameSize: Size;
    modelVersion: string | null;
    getCourtLock: () => CourtLockSidecar | null;
  }) {
    this.recorder = params.recorder;
    this.store = params.store;
    this.id = params.id;
    this.videoFilename = params.videoFilename;
    this.mimeType = params.mimeType;
    this.startedAt = params.startedAt;
    this.startPerfMs = performance.now();
    this.frameSize = params.frameSize;
    this.modelVersion = params.modelVersion;
    this.getCourtLock = params.getCourtLock;
  }

  static async start(options: StartRecordingOptions): Promise<MatchRecorder> {
    const selected = selectSupportedMimeType();
    const now = new Date();
    const id = makeRecordingId(now);
    const startedAt = now.toISOString();

    const recorderOptions: MediaRecorderOptions = {
      videoBitsPerSecond: VIDEO_BITS_PER_SECOND,
      audioBitsPerSecond: AUDIO_BITS_PER_SECOND,
      ...(selected.mimeType ? { mimeType: selected.mimeType } : {}),
    };
    const recorder = new MediaRecorder(options.stream, recorderOptions);
    const actualMime = recorder.mimeType || selected.mimeType || "video/webm";
    const actualExt: "mp4" | "webm" = actualMime.includes("mp4") ? "mp4" : "webm";
    const videoFilename = `${id}.${actualExt}`;

    const initialSidecar = buildRecordingSidecar({
      id,
      videoFilename,
      mimeType: actualMime,
      videoBytes: 0,
      startedAt,
      stoppedAt: startedAt,
      durationSeconds: 0,
      frameSize: options.frameSize,
      modelVersion: options.modelVersion,
      completed: false,
      courtLock: options.getCourtLock(),
    });

    await options.store.openRecording(id, videoFilename, initialSidecar);

    const instance = new MatchRecorder({
      recorder,
      store: options.store,
      id,
      videoFilename,
      mimeType: actualMime,
      startedAt,
      frameSize: options.frameSize,
      modelVersion: options.modelVersion,
      getCourtLock: options.getCourtLock,
    });

    recorder.ondataavailable = (event: BlobEvent) => {
      if (!event.data || event.data.size === 0) return;
      const blob = event.data;
      instance.writeQueue = instance.writeQueue.then(async () => {
        try {
          const buf = await blob.arrayBuffer();
          instance.bytesWritten = await instance.store.appendChunk(instance.id, buf);
        } catch (err) {
          options.onError(
            `Could not write recording data: ${err instanceof Error ? err.message : String(err)}`
          );
          handleInterruption(
            "Storage could not be written, so the Recording was stopped. What was written is saved."
          );
        }
      });
    };

    recorder.onerror = () => {
      options.onError("Recording stopped unexpectedly due to a browser media error.");
    };

    const handleInterruption = (reason: string) => {
      if (instance.finalized || instance.stopPromise) return;
      void instance
        .stop()
        .then((summary) => options.onAutoFinalized(summary, reason))
        .catch((err) =>
          options.onError(
            `Recording interrupted and could not be finalized: ${err instanceof Error ? err.message : String(err)}`
          )
        );
    };

    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") {
        handleInterruption("Page was backgrounded; Recording was finalized and saved.");
      }
    };

    const videoTrack = options.stream.getVideoTracks()[0];
    const onTrackEnded = () => {
      handleInterruption("Camera stopped; Recording was finalized and saved.");
    };

    document.addEventListener("visibilitychange", onVisibilityChange);
    videoTrack?.addEventListener("ended", onTrackEnded);
    instance.cleanupListeners = () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
      videoTrack?.removeEventListener("ended", onTrackEnded);
    };

    recorder.start(TIMESLICE_MS);
    return instance;
  }

  get elapsedSeconds(): number {
    return (performance.now() - this.startPerfMs) / 1000;
  }

  stop(): Promise<StoredRecordingSummary> {
    if (this.stopPromise) return this.stopPromise;
    this.cleanupListeners?.();
    this.cleanupListeners = null;

    this.stopPromise = new Promise<StoredRecordingSummary>((resolve, reject) => {
      const finish = async () => {
        try {
          await this.writeQueue;
          const stoppedAt = new Date().toISOString();
          const durationSeconds = Math.max(0, (performance.now() - this.startPerfMs) / 1000);
          const sidecar = buildRecordingSidecar({
            id: this.id,
            videoFilename: this.videoFilename,
            mimeType: this.mimeType,
            videoBytes: this.bytesWritten,
            startedAt: this.startedAt,
            stoppedAt,
            durationSeconds,
            frameSize: this.frameSize,
            modelVersion: this.modelVersion,
            completed: true,
            courtLock: this.getCourtLock(),
          });
          const summary = await this.store.finalizeRecording(this.id, sidecar);
          this.finalized = true;
          resolve(summary);
        } catch (error) {
          reject(error);
        }
      };

      if (this.recorder.state === "inactive") {
        void finish();
        return;
      }

      this.recorder.onstop = () => {
        void finish();
      };
      try {
        this.recorder.stop();
      } catch {
        void finish();
      }
    });

    return this.stopPromise;
  }
}
