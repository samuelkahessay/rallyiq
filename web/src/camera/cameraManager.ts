export interface RearLensPair {
  readonly ultraWideId: string;
  readonly wideId: string;
}

export interface CameraOpenResult {
  readonly stream: MediaStream;
  readonly audioEnabled: boolean;
  readonly audioWarning: string | null;
  readonly lenses: RearLensPair | null;
  readonly activeLens: "ultrawide" | "wide";
}

function buildVideoConstraints(deviceId?: string): MediaTrackConstraints {
  const base: MediaTrackConstraints = {
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 30 },
  };
  if (deviceId) {
    return { ...base, deviceId: { exact: deviceId } };
  }
  return { ...base, facingMode: { ideal: "environment" } };
}

/**
 * Enumerates video devices and returns a rear 0.5x / 1x pair ONLY when both an ultra-wide
 * rear lens and a standard rear lens are explicitly named by the browser. Never guesses.
 */
export async function detectRearLenses(): Promise<RearLensPair | null> {
  if (!navigator.mediaDevices?.enumerateDevices) return null;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter(
      (d) => d.kind === "videoinput" && d.deviceId && d.label
    );
    if (cameras.length < 2) return null;

    const isFront = (label: string) => /front|facetime|user|selfie/i.test(label);
    const isUltraWide = (label: string) =>
      !isFront(label) && /ultra\s*-?\s*wide|0\.5\s*x/i.test(label);
    const isStandardRear = (label: string) =>
      !isFront(label) &&
      !isUltraWide(label) &&
      !/telephoto|macro|dual|triple|depth|lidar/i.test(label) &&
      /back|rear|environment|wide/i.test(label);

    const ultra = cameras.find((d) => isUltraWide(d.label));
    const wide = cameras.find(
      (d) => d.deviceId !== ultra?.deviceId && isStandardRear(d.label)
    );
    if (ultra && wide) {
      return { ultraWideId: ultra.deviceId, wideId: wide.deviceId };
    }
    return null;
  } catch {
    return null;
  }
}

async function acquireStream(
  videoConstraints: MediaTrackConstraints,
  withAudio: boolean
): Promise<{
  stream: MediaStream;
  audioEnabled: boolean;
  audioWarning: string | null;
}> {
  if (withAudio) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: true,
      });
      return { stream, audioEnabled: true, audioWarning: null };
    } catch (error) {
      // Retry video-only if microphone was denied or unavailable.
      const name = error instanceof DOMException ? error.name : "";
      if (
        name === "NotAllowedError" ||
        name === "PermissionDeniedError" ||
        name === "NotFoundError" ||
        name === "OverconstrainedError" ||
        name === "NotReadableError"
      ) {
        const videoOnly = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });
        return {
          stream: videoOnly,
          audioEnabled: false,
          audioWarning:
            "Microphone access is off. Recording will continue without sound.",
        };
      }
      throw error;
    }
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    video: videoConstraints,
    audio: false,
  });
  return {
    stream,
    audioEnabled: false,
    audioWarning:
      "Microphone access is off. Recording will continue without sound.",
  };
}

export function stopMediaStream(stream: MediaStream | null): void {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

/**
 * Opens the rear camera (preferring 0.5x ultra-wide when both rear lenses are reliably listed),
 * with audio if permitted, falling back to video-only when microphone access is refused.
 */
export async function openCourtCamera(): Promise<CameraOpenResult> {
  const initial = await acquireStream(buildVideoConstraints(), true);
  const lenses = await detectRearLenses();

  if (lenses) {
    const activeId = initial.stream.getVideoTracks()[0]?.getSettings().deviceId;
    if (activeId !== lenses.ultraWideId) {
      try {
        stopMediaStream(initial.stream);
        const switched = await acquireStream(
          buildVideoConstraints(lenses.ultraWideId),
          initial.audioEnabled
        );
        return {
          stream: switched.stream,
          audioEnabled: switched.audioEnabled,
          audioWarning: switched.audioWarning ?? initial.audioWarning,
          lenses,
          activeLens: "ultrawide",
        };
      } catch {
        // If switching to ultra-wide fails, reopen standard rear camera.
        const fallback = await acquireStream(
          buildVideoConstraints(),
          initial.audioEnabled
        );
        return {
          stream: fallback.stream,
          audioEnabled: fallback.audioEnabled,
          audioWarning: fallback.audioWarning ?? initial.audioWarning,
          lenses: null,
          activeLens: "wide",
        };
      }
    }
    return {
      stream: initial.stream,
      audioEnabled: initial.audioEnabled,
      audioWarning: initial.audioWarning,
      lenses,
      activeLens: "ultrawide",
    };
  }

  return {
    stream: initial.stream,
    audioEnabled: initial.audioEnabled,
    audioWarning: initial.audioWarning,
    lenses: null,
    activeLens: "wide",
  };
}

export async function switchCameraLens(
  currentStream: MediaStream | null,
  deviceId: string,
  withAudio: boolean
): Promise<{
  stream: MediaStream;
  audioEnabled: boolean;
  audioWarning: string | null;
}> {
  stopMediaStream(currentStream);
  return acquireStream(buildVideoConstraints(deviceId), withAudio);
}

export function formatCameraError(error: unknown): {
  title: string;
  detail: string;
} {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return {
      title: "Camera permission was denied",
      detail:
        "Allow camera access for this site in your browser settings, then tap Open camera again.",
    };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return {
      title: "No camera found",
      detail:
        "This device does not appear to have an accessible rear camera.",
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return {
      title: "Camera is in use",
      detail:
        "Another app or tab is using the camera. Close it and try again.",
    };
  }
  if (name === "SecurityError") {
    return {
      title: "Camera blocked by browser security",
      detail:
        "Make sure this page is opened over HTTPS in Safari or Chrome.",
    };
  }
  return {
    title: "Could not open the camera",
    detail: error instanceof Error ? error.message : String(error),
  };
}
