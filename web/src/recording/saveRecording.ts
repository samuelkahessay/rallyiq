import type { RecordingSidecar } from "./types";
import { sidecarFilenameFor } from "./sidecar";

export type SaveOutcome = "shared" | "downloaded" | "cancelled";

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/**
 * Saves the video file using the Web Share API when `navigator.canShare({ files })` allows it
 * (offering "Save Video" on iPhone), falling back to a direct download link.
 */
export async function saveVideoFile(file: File): Promise<SaveOutcome> {
  if (
    typeof navigator.canShare === "function" &&
    typeof navigator.share === "function"
  ) {
    try {
      if (navigator.canShare({ files: [file] })) {
        await navigator.share({
          files: [file],
          title: file.name,
        });
        return "shared";
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return "cancelled";
      }
      // Fall through to direct download on unexpected Web Share failures.
    }
  }

  triggerDownload(file, file.name);
  return "downloaded";
}

/**
 * Saves the Court Lock JSON sidecar alongside the video.
 */
export async function saveSidecarJson(sidecar: RecordingSidecar): Promise<SaveOutcome> {
  const filename = sidecarFilenameFor(sidecar.videoFilename);
  const json = JSON.stringify(sidecar, null, 2) + "\n";
  const file = new File([json], filename, { type: "application/json" });

  if (
    typeof navigator.canShare === "function" &&
    typeof navigator.share === "function"
  ) {
    try {
      if (navigator.canShare({ files: [file] })) {
        await navigator.share({
          files: [file],
          title: filename,
        });
        return "shared";
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return "cancelled";
      }
    }
  }

  triggerDownload(file, filename);
  return "downloaded";
}
