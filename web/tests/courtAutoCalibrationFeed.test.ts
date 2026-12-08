import { describe, expect, it } from "vitest";
import {
  type CameraFrame,
  CourtAutoCalibrationFeed,
  type CourtKeypointDetecting,
  type CourtKeypointObservation,
  LANDMARK_ORDER,
  LiveOverlayProjection,
  Matrix3,
  SquashCourtGeometry,
} from "../src/court";

const sourceSize = { width: 1920, height: 1080 };
const homography = Matrix3.fromColumns(
  { x: 175, y: 10, z: 0 },
  { x: 5, y: 80, z: 0.012 },
  { x: 600, y: 300, z: 1 }
);

function observation(h: Matrix3): CourtKeypointObservation {
  const keypoints: CourtKeypointObservation["keypoints"] = {};
  for (const landmark of LANDMARK_ORDER) {
    const court = SquashCourtGeometry.courtMeters(landmark);
    if (!court) continue;
    const pixel = h.project(court);
    keypoints[landmark] = {
      position: { x: pixel.x / sourceSize.width, y: pixel.y / sourceSize.height },
      confidence: 0.95,
    };
  }
  return { keypoints };
}

class QueueDetector implements CourtKeypointDetecting {
  callCount = 0;
  private readonly constant: CourtKeypointObservation | null | undefined;
  private readonly queue: (CourtKeypointObservation | null)[];

  constructor(opts: {
    returning?: CourtKeypointObservation | null;
    queue?: (CourtKeypointObservation | null)[];
  }) {
    this.constant = opts.returning;
    this.queue = opts.queue ? [...opts.queue] : [];
  }

  async detect(): Promise<CourtKeypointObservation | null> {
    this.callCount += 1;
    if (this.constant !== undefined) return this.constant;
    return this.queue.shift() ?? null;
  }
}

const dummyRgb = new Uint8Array(64 * 64 * 3);
function makeFrame(time: number): CameraFrame {
  return { width: 64, height: 64, time, rgb: dummyRgb };
}

describe("CourtAutoCalibrationFeed (ported from CourtAutoCalibrationFeedTests.swift)", () => {
  it("publishes debug line and locked fit", async () => {
    const detector = new QueueDetector({ returning: observation(homography) });
    const feed = new CourtAutoCalibrationFeed(detector, true, {
      warmupFrames: 2,
      lockHoldFrames: 1,
      recheckInterval: 100,
    });

    await feed.process(makeFrame(0), sourceSize);
    const output = await feed.process(makeFrame(0.1), sourceSize);

    expect(output.fit?.quality).toBe("full");
    expect(output.isRecheckingHeldFit).toBe(false);
    expect(output.debugLine).toContain("model:ON");
    expect(output.debugLine).toContain("1920x1080");
    expect(output.debugLine).toContain("LOCK(full)");
    expect(detector.callCount).toBe(2);
  });

  it("flags held fit during recheck", async () => {
    const detector = new QueueDetector({ queue: [observation(homography)] });
    const feed = new CourtAutoCalibrationFeed(detector, true, {
      warmupFrames: 1,
      lockHoldFrames: 1,
      recheckInterval: 1.0,
      recheckWarmupFrames: 1,
    });

    const locked = await feed.process(makeFrame(0), sourceSize);
    expect(locked.fit?.quality).toBe("full");
    expect(locked.isRecheckingHeldFit).toBe(false);

    const rechecking = await feed.process(makeFrame(1.5), sourceSize);
    expect(rechecking.fit?.homography.equals(locked.fit!.homography)).toBe(true);
    expect(rechecking.isRecheckingHeldFit).toBe(true);
    expect(rechecking.debugLine).toContain("RECHECK(full)");
  });
});

describe("LiveOverlayProjection", () => {
  it("letterboxes 16:9 video in wider and taller containers and round-trips coordinates", () => {
    const src = { width: 1920, height: 1080 };
    const wideRect = LiveOverlayProjection.fittedRect(src, { width: 1000, height: 450 });
    expect(wideRect.width).toBeCloseTo(800, 6);
    expect(wideRect.height).toBeCloseTo(450, 6);
    expect(wideRect.x).toBeCloseTo(100, 6);
    expect(wideRect.y).toBeCloseTo(0, 6);

    const tallRect = LiveOverlayProjection.fittedRect(src, { width: 640, height: 800 });
    expect(tallRect.width).toBeCloseTo(640, 6);
    expect(tallRect.height).toBeCloseTo(360, 6);
    expect(tallRect.x).toBeCloseTo(0, 6);
    expect(tallRect.y).toBeCloseTo(220, 6);

    const px = { x: 960, y: 540 };
    const view = LiveOverlayProjection.viewPoint(px, src, wideRect);
    expect(view.x).toBeCloseTo(500, 6);
    expect(view.y).toBeCloseTo(225, 6);
    const back = LiveOverlayProjection.pixelPoint(view, src, wideRect);
    expect(back.x).toBeCloseTo(px.x, 6);
    expect(back.y).toBeCloseTo(px.y, 6);
  });
});
