import { useEffect, useRef, useState } from "preact/hooks";
import type { RearLensPair } from "../camera/cameraManager";
import type { Size } from "../court";
import type { StoredRecordingSummary } from "../recording/types";
import type {
  CourtFeedUpdate,
  CourtWorkerClient,
  CourtWorkerStatus,
  InferenceStats,
} from "../worker/courtWorkerClient";
import { CourtOverlayCanvas } from "./CourtOverlayCanvas";

export type CaptureStage = "setup" | "recording" | "ready";

export interface CaptureScreenProps {
  readonly stream: MediaStream;
  readonly stage: CaptureStage;
  readonly workerClient: CourtWorkerClient | null;
  readonly workerStatus: CourtWorkerStatus;
  readonly feedOutput: CourtFeedUpdate | null;
  readonly inferenceStats: InferenceStats;
  readonly lenses: RearLensPair | null;
  readonly activeLens: "ultrawide" | "wide";
  readonly switchingLens: boolean;
  readonly audioWarning: string | null;
  readonly storageMode: "opfs" | "memory";
  readonly storageWarning: string | null;
  readonly recordingError: string | null;
  readonly recordingElapsedSec: number;
  readonly finishedRecording: StoredRecordingSummary | null;
  readonly savingBusy: boolean;
  readonly saveMessage: string | null;
  readonly onVideoSizeChange: (size: Size) => void;
  readonly onSwitchLens: (lens: "ultrawide" | "wide") => void;
  readonly onStartRecording: () => void;
  readonly onStopRecording: () => void;
  readonly onSaveVideo: () => void;
  readonly onSaveSidecar: () => void;
  readonly onRetake: () => void;
  readonly onBack: () => void;
}

const FALLBACK_UNLOCK_DELAY_MS = 20_000;
// The calibrator's debug line is for development: add `?debug` to the address to see it.
const SHOW_DEBUG_LINE = new URLSearchParams(window.location.search).has("debug");

function formatClock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

export function CaptureScreen({
  stream,
  stage,
  workerClient,
  workerStatus,
  feedOutput,
  inferenceStats,
  lenses,
  activeLens,
  switchingLens,
  audioWarning,
  storageMode,
  storageWarning,
  recordingError,
  recordingElapsedSec,
  finishedRecording,
  savingBusy,
  saveMessage,
  onVideoSizeChange,
  onSwitchLens,
  onStartRecording,
  onStopRecording,
  onSaveVideo,
  onSaveSidecar,
  onRetake,
  onBack,
}: CaptureScreenProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sessionStartRef = useRef<number>(performance.now());

  const [sourceSize, setSourceSize] = useState<Size>({ width: 0, height: 0 });
  const [isPortrait, setIsPortrait] = useState<boolean>(
    () => window.innerWidth <= window.innerHeight
  );
  const [timedOutWithoutLock, setTimedOutWithoutLock] = useState(false);

  // Track viewport orientation.
  useEffect(() => {
    const update = () => {
      setIsPortrait(window.innerWidth <= window.innerHeight);
    };
    window.addEventListener("resize", update);
    window.addEventListener("orientationchange", update);
    return () => {
      window.removeEventListener("resize", update);
      window.removeEventListener("orientationchange", update);
    };
  }, []);

  // Attach MediaStream to the video element.
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.srcObject = stream;
    sessionStartRef.current = performance.now();

    const syncDimensions = () => {
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        const next = { width: video.videoWidth, height: video.videoHeight };
        setSourceSize(next);
        onVideoSizeChange(next);
      }
    };

    video.addEventListener("loadedmetadata", syncDimensions);
    video.addEventListener("resize", syncDimensions);
    void video.play().catch(() => {});
    syncDimensions();

    return () => {
      video.removeEventListener("loadedmetadata", syncDimensions);
      video.removeEventListener("resize", syncDimensions);
    };
  }, [stream, onVideoSizeChange]);

  // A held fit under re-check still counts: re-checks run every few seconds, and Record must
  // not go disabled each time.
  const courtLocked = Boolean(feedOutput?.fit);

  // After ~20 seconds in setup without Court Lock, reveal framing advice + fallback Record action.
  useEffect(() => {
    if (stage !== "setup" || courtLocked) {
      setTimedOutWithoutLock(false);
      return;
    }
    const timer = window.setTimeout(() => {
      setTimedOutWithoutLock(true);
    }, FALLBACK_UNLOCK_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [stage, courtLocked, stream]);

  // Pump full-resolution frames to the Court Lock worker whenever it is idle.
  useEffect(() => {
    if (!workerClient || !workerStatus.ready || !workerStatus.modelAvailable) {
      return;
    }
    if (stage === "ready") return;

    let cancelled = false;
    let rafId = 0;

    const pump = () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (
        video &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0
      ) {
        const timeSec = (performance.now() - sessionStartRef.current) / 1000;
        if (workerClient.canAcceptFrame(timeSec)) {
          let canvas = captureCanvasRef.current;
          if (!canvas) {
            canvas = document.createElement("canvas");
            captureCanvasRef.current = canvas;
          }
          if (
            canvas.width !== video.videoWidth ||
            canvas.height !== video.videoHeight
          ) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
          const ctx = canvas.getContext("2d", { willReadFrequently: true });
          if (ctx) {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            workerClient.sendFrame(
              imageData.data.buffer,
              canvas.width,
              canvas.height,
              timeSec
            );
          }
        }
      }
      rafId = window.requestAnimationFrame(pump);
    };

    rafId = window.requestAnimationFrame(pump);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [workerClient, workerStatus.ready, workerStatus.modelAvailable, stage]);

  // Exact iOS status chip strings from LiveCourtCaptureView.swift.
  let courtChipText: string;
  let courtChipClass = "chip";
  if (!workerStatus.ready) {
    courtChipText = "Finding court…";
  } else if (!workerStatus.modelAvailable) {
    courtChipText = "Court not locked";
  } else if (feedOutput?.fit) {
    if (feedOutput.isRecheckingHeldFit) {
      courtChipText = "Re-checking court…";
      courtChipClass = "chip chip-recheck";
    } else {
      courtChipText = "Court locked";
      courtChipClass = "chip chip-locked";
    }
  } else {
    courtChipText = "Finding court…";
  }

  const mustRotate = isPortrait && stage === "setup";
  const modelUnavailable = workerStatus.ready && !workerStatus.modelAvailable;
  const fallbackSuggested =
    stage === "setup" &&
    !courtLocked &&
    (modelUnavailable ||
      feedOutput?.stateKind === "fallbackRequired" ||
      timedOutWithoutLock);

  const summaryLine = finishedRecording
    ? `${formatClock(finishedRecording.durationSeconds)} · ${
        finishedRecording.hasCourtLock ? "Court locked" : "Court not locked"
      }`
    : "";

  return (
    <div class="capture-screen">
      <div class="preview-layer">
        <video
          ref={videoRef}
          class="preview-video"
          playsInline
          muted
          autoPlay
        />
        <CourtOverlayCanvas
          fit={feedOutput?.fit ?? null}
          sourceSize={sourceSize}
          showReferenceGuide={stage === "setup" && !feedOutput?.fit}
        />
      </div>

      <div class="hud-layer">
        <div class="top-bar">
          <div class="top-left">
            <div class="chip-row">
              {(stage === "setup" || stage === "ready") && (
                <button
                  type="button"
                  class="btn btn-ghost btn-compact"
                  onClick={onBack}
                >
                  {stage === "ready" ? "Done" : "Back"}
                </button>
              )}

              {stage === "recording" && (
                <span
                  class="chip chip-recording"
                  data-testid="recording-clock"
                  aria-live="off"
                >
                  <span class="status-dot status-dot-pulse" />
                  {formatClock(recordingElapsedSec)}
                </span>
              )}

              <span
                class={courtChipClass}
                data-testid="court-status-chip"
                data-state={feedOutput?.stateKind ?? "init"}
                data-inference-avg-ms={
                  inferenceStats.avgMs !== null
                    ? inferenceStats.avgMs.toFixed(1)
                    : ""
                }
                data-inference-count={String(inferenceStats.sampleCount)}
                role="status"
                aria-live="polite"
              >
                <span class="status-dot" />
                {courtChipText}
              </span>
            </div>

            {modelUnavailable && (
              <div class="banner-pill" role="status">
                Court Lock is unavailable on this browser or model load failed.
                You can still record.
              </div>
            )}

            {audioWarning && stage !== "ready" && (
              <div class="banner-pill" role="status">
                {audioWarning}
              </div>
            )}

            {storageMode === "memory" && stage !== "ready" && (
              <div class="banner-pill" role="status">
                Saving in memory (OPFS unavailable). Save promptly after stopping.
              </div>
            )}

            {storageWarning && stage === "setup" && (
              <div class="banner-pill" role="status">
                {storageWarning}
              </div>
            )}

            {recordingError && (
              <div class="banner-pill banner-danger" role="alert">
                {recordingError}
              </div>
            )}
          </div>
        </div>

        {mustRotate && (
          <div class="center-prompt" role="status">
            Rotate to landscape to record
          </div>
        )}

        {stage === "ready" && finishedRecording ? (
          <section class="summary-panel interactive" aria-label="Recording ready">
            <div>
              <h2 class="summary-title">Recording ready</h2>
              <p class="summary-line">{summaryLine}</p>
            </div>

            {saveMessage && (
              <div class="notice">
                <p class="notice-detail">{saveMessage}</p>
              </div>
            )}

            <div class="summary-actions">
              <button
                type="button"
                class="btn btn-neutral"
                disabled={savingBusy}
                onClick={onRetake}
              >
                Retake
              </button>
              <button
                type="button"
                class="btn btn-primary"
                disabled={savingBusy}
                onClick={onSaveVideo}
              >
                {savingBusy ? "Preparing…" : "Save"}
              </button>
            </div>

            <button
              type="button"
              class="btn btn-neutral btn-compact"
              disabled={savingBusy}
              onClick={onSaveSidecar}
            >
              Save Court Lock data (.json)
            </button>
          </section>
        ) : (
          <div class="bottom-area">
            <div class="bottom-left">
              {fallbackSuggested && !mustRotate && (
                <div class="framing-advice">
                  {modelUnavailable
                    ? "Automatic Court Lock is unavailable. Frame the whole floor from behind the back wall, then record."
                    : "Having trouble locking onto the court. Show the whole floor from behind the back wall, with the front wall and both side walls in view."}
                </div>
              )}

              {SHOW_DEBUG_LINE && feedOutput?.debugLine && (
                <div class="debug-line" data-testid="court-debug-line">
                  {feedOutput.debugLine}
                  {inferenceStats.lastMs !== null
                    ? ` · ${inferenceStats.lastMs.toFixed(0)}ms`
                    : ""}
                </div>
              )}
            </div>

            <div class="controls-dock">
              {stage === "setup" && lenses && (
                <div class="lens-toggle interactive" role="group" aria-label="Camera lens">
                  <button
                    type="button"
                    class={`lens-btn ${activeLens === "ultrawide" ? "lens-btn-active" : ""}`}
                    disabled={switchingLens}
                    onClick={() => onSwitchLens("ultrawide")}
                  >
                    0.5×
                  </button>
                  <button
                    type="button"
                    class={`lens-btn ${activeLens === "wide" ? "lens-btn-active" : ""}`}
                    disabled={switchingLens}
                    onClick={() => onSwitchLens("wide")}
                  >
                    1×
                  </button>
                </div>
              )}

              {stage === "recording" ? (
                <button
                  type="button"
                  class="btn btn-tin record-btn"
                  data-testid="stop-button"
                  onClick={onStopRecording}
                >
                  Stop
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    class="btn btn-primary record-btn"
                    data-testid="record-button"
                    disabled={mustRotate || !courtLocked}
                    onClick={onStartRecording}
                  >
                    Record
                  </button>

                  {fallbackSuggested && (
                    <button
                      type="button"
                      class="btn btn-ghost record-fallback-btn"
                      data-testid="record-without-lock-button"
                      disabled={mustRotate}
                      onClick={onStartRecording}
                    >
                      Record without Court Lock
                    </button>
                  )}
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
