export interface EnvironmentIssue {
  readonly code:
    | "in-app-browser"
    | "insecure-context"
    | "no-get-user-media"
    | "no-media-recorder"
    | "no-webassembly";
  readonly title: string;
  readonly detail: string;
  readonly blocking: boolean;
}

const IN_APP_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  [/Instagram/i, "Instagram"],
  [/FBAN|FBAV|FB_IAB|Messenger/i, "Facebook / Messenger"],
  [/Line\//i, "LINE"],
  [/MicroMessenger/i, "WeChat"],
  [/BytedanceWebview|Musical_ly|TikTok/i, "TikTok"],
  [/Snapchat/i, "Snapchat"],
  [/LinkedInApp/i, "LinkedIn"],
  [/Twitter/i, "X / Twitter"],
  [/WhatsApp/i, "WhatsApp"],
];

export function detectInAppBrowser(userAgent: string): string | null {
  for (const [pattern, name] of IN_APP_PATTERNS) {
    if (pattern.test(userAgent)) return name;
  }
  return null;
}

export function isIOSUserAgent(userAgent: string): boolean {
  return /iPhone|iPad|iPod/i.test(userAgent);
}

/**
 * Checks browser capabilities and detects in-app webviews where the camera is blocked.
 */
export function checkEnvironment(): EnvironmentIssue[] {
  const issues: EnvironmentIssue[] = [];
  const ua = typeof navigator !== "undefined" ? navigator.userAgent : "";
  const inApp = detectInAppBrowser(ua);

  if (inApp) {
    const targetBrowser = isIOSUserAgent(ua) ? "Safari" : "your browser";
    issues.push({
      code: "in-app-browser",
      title: `Open this page in ${targetBrowser}`,
      detail: `${inApp}'s built-in browser blocks camera access or video recording. Use the share or menu button to open this link in ${targetBrowser}.`,
      blocking: true,
    });
  }

  if (typeof window !== "undefined" && !window.isSecureContext) {
    issues.push({
      code: "insecure-context",
      title: "HTTPS is required for the camera",
      detail:
        "Browsers only allow camera access on HTTPS pages (or localhost). Open this page over HTTPS.",
      blocking: true,
    });
  }

  if (
    typeof navigator === "undefined" ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getUserMedia !== "function"
  ) {
    issues.push({
      code: "no-get-user-media",
      title: "Camera access is unavailable",
      detail:
        "This browser does not support camera capture. Open this page in Safari on iPhone or Chrome on Android.",
      blocking: true,
    });
  }

  if (typeof MediaRecorder === "undefined") {
    issues.push({
      code: "no-media-recorder",
      title: "Video recording is not supported",
      detail:
        "This browser does not support MediaRecorder. Update iOS / Safari or open this page in a current mobile browser.",
      blocking: true,
    });
  }

  if (typeof WebAssembly === "undefined") {
    issues.push({
      code: "no-webassembly",
      title: "Court Lock requires WebAssembly",
      detail:
        "This browser cannot run WebAssembly, so automatic Court Lock is unavailable. You can still record manually.",
      blocking: false,
    });
  }

  return issues;
}
