import { describe, expect, it } from "vitest";
import { detectInAppBrowser, isIOSUserAgent } from "../src/camera/environment";
import {
  CourtHomography,
  LANDMARK_ORDER,
  Matrix3,
  SquashCourtGeometry,
} from "../src/court";
import {
  buildCourtLockSidecar,
  buildRecordingSidecar,
  sidecarFilenameFor,
} from "../src/recording/sidecar";

describe("Environment detection", () => {
  it("detects common in-app webviews and ignores Safari/Chrome", () => {
    expect(
      detectInAppBrowser(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 Instagram 350.0.0"
      )
    ).toBe("Instagram");
    expect(
      detectInAppBrowser(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) [FBAN/MessengerForiOS;FBAV/470.0]"
      )
    ).toBe("Facebook / Messenger");
    expect(
      detectInAppBrowser(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"
      )
    ).toBeNull();
    expect(
      isIOSUserAgent(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Safari/604.1"
      )
    ).toBe(true);
  });
});

describe("Recording sidecar", () => {
  const homography = new CourtHomography(
    Matrix3.fromColumns(
      { x: 175, y: 10, z: 0 },
      { x: 5, y: 80, z: 0.012 },
      { x: 400, y: 200, z: 1 }
    )
  );

  it("serializes locked Court Lock metadata and omits stale rechecking fits", () => {
    const fit = {
      homography,
      inliers: LANDMARK_ORDER,
      reprojectionErrorPx: 1.456,
      quality: "full" as const,
    };

    expect(buildCourtLockSidecar(fit, true, null)?.recheckInProgress).toBe(true);

    const courtLock = buildCourtLockSidecar(fit, false, {
      accepted: true,
      reason: "ok",
    });
    expect(courtLock).not.toBeNull();
    expect(courtLock!.quality).toBe("full");
    expect(courtLock!.lineRefinerAccepted).toBe(true);
    expect(courtLock!.homography).toHaveLength(9);
    expect(Object.keys(courtLock!.landmarksPx)).toHaveLength(10);

    const tExpected = homography.pixel(SquashCourtGeometry.tPointM);
    expect(courtLock!.landmarksPx.t_point[0]).toBeCloseTo(tExpected.x, 1);
    expect(courtLock!.landmarksPx.t_point[1]).toBeCloseTo(tExpected.y, 1);

    const sidecar = buildRecordingSidecar({
      id: "rallyiq-test",
      videoFilename: "rallyiq-test.mp4",
      mimeType: "video/mp4",
      videoBytes: 123456,
      startedAt: "2026-12-08T10:00:00.000Z",
      stoppedAt: "2026-12-08T10:01:00.000Z",
      durationSeconds: 60,
      frameSize: { width: 1920, height: 1080 },
      modelVersion: "v0.1",
      completed: true,
      courtLock,
    });
    expect(sidecar.version).toBe(1);
    expect(sidecarFilenameFor(sidecar.videoFilename)).toBe(
      "rallyiq-test.court-lock.json"
    );
  });
});
