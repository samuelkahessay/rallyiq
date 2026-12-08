import type { EnvironmentIssue } from "../camera/environment";
import type { StoredRecordingSummary } from "../recording/types";

export interface StartScreenProps {
  readonly envIssues: readonly EnvironmentIssue[];
  readonly cameraError: { readonly title: string; readonly detail: string } | null;
  readonly openingCamera: boolean;
  readonly storageMode: "opfs" | "memory";
  readonly storageWarning: string | null;
  readonly recordings: readonly StoredRecordingSummary[];
  readonly busyRecordingId: string | null;
  readonly onOpenCamera: () => void;
  readonly onSaveVideo: (recording: StoredRecordingSummary) => void;
  readonly onSaveSidecar: (recording: StoredRecordingSummary) => void;
  readonly onDeleteRecording: (recording: StoredRecordingSummary) => void;
}

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatTimestamp(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function StartScreen({
  envIssues,
  cameraError,
  openingCamera,
  storageMode,
  storageWarning,
  recordings,
  busyRecordingId,
  onOpenCamera,
  onSaveVideo,
  onSaveSidecar,
  onDeleteRecording,
}: StartScreenProps) {
  const hasBlocker = envIssues.some((issue) => issue.blocking);

  return (
    <main class="start-screen">
      <div class="start-container">
        <header class="brand-header">
          <h1 class="brand-title">RallyIQ</h1>
        </header>

        <section class="card">
          <p class="lead">
            Record your squash match from behind the back wall. RallyIQ finds
            the court lines by itself.
          </p>
          <ol class="steps">
            <li>
              Prop your phone behind the back wall, in landscape, facing the
              front wall.
            </li>
            <li>Fit the whole floor in the picture.</li>
            <li>Wait for “Court locked”, then tap Record.</li>
          </ol>
          <p class="privacy-note">
            Everything runs on this phone. Your video is never uploaded.
          </p>

          {envIssues.map((issue) => (
            <div
              key={issue.code}
              class={`notice ${issue.blocking ? "notice-danger" : "notice-warning"}`}
              role="alert"
            >
              <p class="notice-title">{issue.title}</p>
              <p class="notice-detail">{issue.detail}</p>
            </div>
          ))}

          {cameraError && (
            <div class="notice notice-danger" role="alert">
              <p class="notice-title">{cameraError.title}</p>
              <p class="notice-detail">{cameraError.detail}</p>
            </div>
          )}

          {storageMode === "memory" && (
            <div class="notice notice-warning" role="status">
              <p class="notice-title">Limited browser storage</p>
              <p class="notice-detail">
                This browser does not support on-device file streaming (OPFS).
                Recordings are held in memory until you save them and may be
                lost if the page closes.
              </p>
            </div>
          )}

          {storageWarning && (
            <div class="notice notice-warning" role="status">
              <p class="notice-title">Low storage space</p>
              <p class="notice-detail">{storageWarning}</p>
            </div>
          )}

          <button
            type="button"
            class="btn btn-primary"
            disabled={hasBlocker || openingCamera}
            onClick={onOpenCamera}
          >
            {openingCamera ? "Opening camera…" : "Open camera"}
          </button>
        </section>

        {recordings.length > 0 && (
          <section class="recordings-list" aria-label="Recordings on this phone">
            <h2 class="section-heading">Recordings on this phone</h2>
            {recordings.map((rec) => {
              const busy = busyRecordingId === rec.id;
              return (
                <article
                  key={rec.id}
                  class="recording-row"
                  data-testid="saved-recording-item"
                >
                  <div class="recording-meta">
                    <span class="recording-date">
                      {formatTimestamp(rec.startedAt)}
                    </span>
                    <span
                      class={`badge ${rec.hasCourtLock ? "badge-locked" : "badge-unlocked"}`}
                    >
                      {rec.hasCourtLock ? "Court locked" : "No Court Lock"}
                    </span>
                  </div>
                  <div class="recording-details">
                    {rec.durationSeconds > 0
                      ? `${formatDuration(rec.durationSeconds)} · `
                      : ""}
                    {formatBytes(rec.videoBytes)}
                    {!rec.completed ? " · Recovered" : ""}
                  </div>
                  <div class="recording-actions">
                    <button
                      type="button"
                      class="btn btn-primary btn-compact"
                      disabled={busy}
                      onClick={() => onSaveVideo(rec)}
                    >
                      Save
                    </button>
                    <button
                      type="button"
                      class="btn btn-neutral btn-compact"
                      disabled={busy}
                      onClick={() => onSaveSidecar(rec)}
                    >
                      Court Lock JSON
                    </button>
                    <button
                      type="button"
                      class="btn btn-danger-outline btn-compact"
                      disabled={busy}
                      onClick={() => onDeleteRecording(rec)}
                    >
                      Delete
                    </button>
                  </div>
                </article>
              );
            })}
          </section>
        )}
      </div>
    </main>
  );
}
