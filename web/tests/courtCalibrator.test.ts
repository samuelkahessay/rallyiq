import { describe, expect, it } from "vitest";
import {
  ALL_LANDMARKS,
  type CalibrationLandmark,
  type CalibrationQuality,
  type CameraFrame,
  type CourtCalibrationFit,
  type CourtCalibrationState,
  CourtCalibrator,
  type CourtFitRefining,
  CourtHomography,
  type CourtKeypointDetecting,
  type CourtKeypointObservation,
  type CourtLineImage,
  type CourtLineRefinement,
  type CourtPoint,
  DEFAULT_CALIBRATOR_CONFIGURATION,
  Matrix3,
  SquashCourtGeometry,
  type Vec2,
} from "../src/court";

const trueH = Matrix3.fromColumns(
  { x: 175, y: 10, z: 0 },
  { x: 5, y: 80, z: 0.012 },
  { x: 400, y: 200, z: 1 }
);

const shiftedH = Matrix3.fromColumns(
  { x: 175, y: 10, z: 0 },
  { x: 5, y: 80, z: 0.012 },
  { x: 600, y: 300, z: 1 }
);

const clusteredH = Matrix3.fromColumns(
  { x: 8, y: 0, z: 0 },
  { x: 1, y: 4, z: 0 },
  { x: 500, y: 500, z: 1 }
);

const closeBehindBackWallH = Matrix3.fromColumns(
  { x: 120.4839, y: 0, z: 0 },
  { x: -91.6696, y: -14.3326, z: -0.0955 },
  { x: 574.4516, y: 314.7859, z: 1 }
);

const sourceSize = { width: 1920, height: 1080 };

function project(court: Vec2, h: Matrix3): CourtPoint {
  const v = h.apply({ x: court.x, y: court.y, z: 1 });
  return { x: v.x / v.z, y: v.y / v.z };
}

function makeNoise(): () => number {
  let seed = 0x9e3779b97f4a7c15n;
  const mask = (1n << 64n) - 1n;
  return () => {
    seed = (seed * 6364136223846793005n + 1442695040888963407n) & mask;
    return Number(seed >> 33n) / 2147483648 - 1.0;
  };
}

function observation(
  h: Matrix3,
  options: {
    landmarks?: readonly CalibrationLandmark[];
    noise?: () => number;
    outlier?: CalibrationLandmark;
    confidence?: number;
  } = {}
): CourtKeypointObservation {
  const landmarks = options.landmarks ?? ALL_LANDMARKS;
  const confidence = options.confidence ?? 0.9;
  const keypoints: CourtKeypointObservation["keypoints"] = {};

  for (const landmark of landmarks) {
    const meters = SquashCourtGeometry.courtMeters(landmark);
    if (!meters) continue;
    if (landmark === options.outlier) {
      keypoints[landmark] = { position: { x: 0.02, y: 0.97 }, confidence };
      continue;
    }
    let px = project(meters, h);
    if (options.noise) {
      px = { x: px.x + options.noise(), y: px.y + options.noise() };
    }
    keypoints[landmark] = {
      position: { x: px.x / sourceSize.width, y: px.y / sourceSize.height },
      confidence,
    };
  }
  return { keypoints };
}

class FakeCourtKeypointDetector implements CourtKeypointDetecting {
  callCount = 0;
  private readonly mode:
    | { kind: "constant"; value: CourtKeypointObservation | null }
    | { kind: "queue"; values: (CourtKeypointObservation | null)[] };

  constructor(
    arg:
      | { returning: CourtKeypointObservation | null }
      | { queue: (CourtKeypointObservation | null)[] }
  ) {
    if ("queue" in arg) {
      this.mode = { kind: "queue", values: [...arg.queue] };
    } else {
      this.mode = { kind: "constant", value: arg.returning };
    }
  }

  async detect(): Promise<CourtKeypointObservation | null> {
    this.callCount += 1;
    if (this.mode.kind === "constant") return this.mode.value;
    return this.mode.values.shift() ?? null;
  }
}

class ShiftingRefiner implements CourtFitRefining {
  constructor(
    private readonly accepts: boolean,
    private readonly dx = 3
  ) {}

  refine(homography: CourtHomography, _image: CourtLineImage): CourtLineRefinement {
    const shift = Matrix3.fromColumns(
      { x: 1, y: 0, z: 0 },
      { x: 0, y: 1, z: 0 },
      { x: this.dx, y: 0, z: 1 }
    );
    return {
      input: homography,
      homography: this.accepts
        ? new CourtHomography(shift.multiply(homography.courtToPixel))
        : homography,
      accepted: this.accepts,
      reason: this.accepts ? "ok" : "rejected",
      samplesPerLine: {},
      leaveOneOutShiftM: {},
    };
  }
}

const smallPixels = new Uint8Array(64 * 64 * 3);
function smallFrame(time: number): CameraFrame {
  return { width: 64, height: 64, time, rgb: smallPixels };
}

const fullSizePixels = new Uint8Array(1920 * 1080 * 3);
function fullSizeFrame(index: number): CameraFrame {
  return { width: 1920, height: 1080, time: index * 0.4, rgb: fullSizePixels };
}

function fitOf(state: CourtCalibrationState): CourtCalibrationFit | null {
  if (state.kind === "locked") return state.fit;
  if (state.kind === "rechecking") return state.held;
  return null;
}

function qualityOf(state: CourtCalibrationState): CalibrationQuality | null {
  return fitOf(state)?.quality ?? null;
}

function expectPixelMatches(
  state: CourtCalibrationState,
  h: Matrix3,
  shiftedByDx: number
) {
  const locked = fitOf(state)?.homography.pixel(SquashCourtGeometry.tPointM);
  expect(locked).toBeDefined();
  const expected = project(SquashCourtGeometry.tPointM, h);
  expect(Math.abs(locked!.x - (expected.x + shiftedByDx))).toBeLessThanOrEqual(0.01);
  expect(Math.abs(locked!.y - expected.y)).toBeLessThanOrEqual(0.01);
}

async function feed(
  calibrator: CourtCalibrator,
  detector: FakeCourtKeypointDetector,
  start: number,
  end: number
): Promise<{ states: CourtCalibrationState[]; finishedRechecks: number }> {
  const states: CourtCalibrationState[] = [];
  let finished = 0;
  let calls = detector.callCount;
  let detectedLastFrame = false;
  for (let index = start; index < end; index++) {
    states.push(await calibrator.ingest(fullSizeFrame(index), sourceSize));
    const now = detector.callCount;
    if (now === calls && detectedLastFrame) finished += 1;
    detectedLastFrame = now > calls;
    calls = now;
  }
  return { states, finishedRechecks: finished };
}

describe("CourtCalibrator (ported from CourtCalibratorTests.swift)", () => {
  it("initial state is idle", () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: null })
    );
    expect(calibrator.currentState()).toEqual({ kind: "idle" });
  });

  it("locks on full fit held K consecutive frames then halts detection", async () => {
    const fake = new FakeCourtKeypointDetector({ returning: observation(trueH) });
    const calibrator = new CourtCalibrator(fake, undefined, {
      warmupFrames: 3,
      lockHoldFrames: 2,
      recheckInterval: 5,
    });

    const first = await calibrator.ingest(smallFrame(0.0), sourceSize);
    expect(first).toEqual({ kind: "warmingUp", framesSeen: 1 });
    await calibrator.ingest(smallFrame(0.1), sourceSize);

    const third = await calibrator.ingest(smallFrame(0.2), sourceSize);
    expect(fitOf(third)).toBeNull();
    const fourth = await calibrator.ingest(smallFrame(0.3), sourceSize);
    expect(qualityOf(fourth)).toBe("full");

    const callsAtLock = fake.callCount;
    expect(callsAtLock).toBe(4);

    const afterLock = await calibrator.ingest(smallFrame(0.4), sourceSize);
    expect(qualityOf(afterLock)).toBe("full");
    await calibrator.ingest(smallFrame(0.6), sourceSize);
    expect(fake.callCount).toBe(callsAtLock);
  });

  it("warmup median is robust to outlier frames", async () => {
    const noise = makeNoise();
    const queue: (CourtKeypointObservation | null)[] = [];
    for (let index = 0; index < 10; index++) {
      const isOutlier = index === 3 || index === 7;
      queue.push(
        observation(trueH, { noise, outlier: isOutlier ? "t_point" : undefined })
      );
    }
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ queue }),
      undefined,
      { warmupFrames: 10, lockHoldFrames: 1, recheckInterval: 100 }
    );

    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 10; index++) {
      state = await calibrator.ingest(smallFrame(index * 0.1), sourceSize);
    }

    expect(qualityOf(state)).toBe("full");
    expect(fitOf(state)!.reprojectionErrorPx).toBeLessThan(3.0);
  });

  it("degraded fit does not auto-lock", async () => {
    const visible: CalibrationLandmark[] = [
      "front_left",
      "front_right",
      "t_point",
      "service_left_rear",
      "service_right_rear",
    ];
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH, { landmarks: visible }) }),
      undefined,
      {
        warmupFrames: 2,
        lockHoldFrames: 1,
        recheckInterval: 100,
        initialFailureFramesBeforeFallback: 5,
      }
    );

    await calibrator.ingest(smallFrame(0.0), sourceSize);
    const state = await calibrator.ingest(smallFrame(0.1), sourceSize);
    expect(fitOf(state)).toBeNull();
    expect(state.kind).toBe("warmingUp");
  });

  it("implausible clustered full fit falls back to manual", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(clusteredH) }),
      undefined,
      {
        warmupFrames: 2,
        lockHoldFrames: 1,
        recheckInterval: 100,
        initialFailureFramesBeforeFallback: 1,
      }
    );

    await calibrator.ingest(smallFrame(0.0), sourceSize);
    const state = await calibrator.ingest(smallFrame(0.1), sourceSize);
    expect(state).toEqual({ kind: "fallbackRequired" });
  });

  it("persistent single bad landmark still locks after outlier rejection", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH, { outlier: "t_point" }) }),
      undefined,
      { warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100 }
    );

    await calibrator.ingest(smallFrame(0.0), sourceSize);
    const state = await calibrator.ingest(smallFrame(0.1), sourceSize);
    expect(qualityOf(state)).toBe("full");
    expect(fitOf(state)!.inliers).not.toContain("t_point");
  });

  it("insufficient keypoints fall back to manual", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({
        returning: observation(trueH, {
          landmarks: ["front_left", "front_right", "t_point"],
        }),
      }),
      undefined,
      {
        warmupFrames: 2,
        lockHoldFrames: 1,
        recheckInterval: 100,
        initialFailureFramesBeforeFallback: 1,
      }
    );

    await calibrator.ingest(smallFrame(0.0), sourceSize);
    const state = await calibrator.ingest(smallFrame(0.1), sourceSize);
    expect(state).toEqual({ kind: "fallbackRequired" });
  });

  it("graceful nil detector never locks", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: null }),
      undefined,
      {
        warmupFrames: 2,
        lockHoldFrames: 1,
        recheckInterval: 100,
        initialFailureFramesBeforeFallback: 1,
      }
    );

    const states: CourtCalibrationState[] = [];
    for (let index = 0; index < 5; index++) {
      states.push(await calibrator.ingest(smallFrame(index * 0.1), sourceSize));
    }
    expect(states.some((s) => s.kind === "locked")).toBe(false);
    expect(states[states.length - 1]).toEqual({ kind: "fallbackRequired" });
  });

  it("recheck swaps to shifted court only after sustained divergence", async () => {
    const fake = new FakeCourtKeypointDetector({
      queue: [observation(trueH), observation(shiftedH), observation(shiftedH)],
    });
    const calibrator = new CourtCalibrator(fake, undefined, {
      warmupFrames: 1,
      lockHoldFrames: 1,
      recheckInterval: 1.0,
      recheckWarmupFrames: 1,
      recheckDivergenceFramesBeforeSwap: 2,
    });

    const lockA = await calibrator.ingest(smallFrame(0.0), sourceSize);
    const fitA = fitOf(lockA)!;

    const held = await calibrator.ingest(smallFrame(0.5), sourceSize);
    expect(fitOf(held)!.homography.equals(fitA.homography)).toBe(true);
    expect(fake.callCount).toBe(1);

    const firstDivergent = await calibrator.ingest(smallFrame(1.5), sourceSize);
    expect(firstDivergent.kind).toBe("rechecking");
    if (firstDivergent.kind === "rechecking") {
      expect(firstDivergent.held.homography.equals(fitA.homography)).toBe(true);
    }

    const lockB = await calibrator.ingest(smallFrame(1.6), sourceSize);
    expect(qualityOf(lockB)).toBe("full");

    const pA = fitA.homography.pixel(SquashCourtGeometry.tPointM);
    const pB = fitOf(lockB)!.homography.pixel(SquashCourtGeometry.tPointM);
    expect(Math.hypot(pA.x - pB.x, pA.y - pB.y)).toBeGreaterThan(50);
  });

  it("still tripod recheck stays locked without pausing", async () => {
    const fake = new FakeCourtKeypointDetector({ returning: observation(trueH) });
    const calibrator = new CourtCalibrator(fake, undefined, {
      warmupFrames: 1,
      lockHoldFrames: 1,
      recheckInterval: 1.0,
      recheckWarmupFrames: 1,
    });

    const lockA = await calibrator.ingest(smallFrame(0.0), sourceSize);
    const fitA = fitOf(lockA)!;

    const reverified = await calibrator.ingest(smallFrame(1.5), sourceSize);
    expect(reverified.kind).toBe("locked");
    if (reverified.kind === "locked") {
      expect(reverified.fit.homography.equals(fitA.homography)).toBe(true);
    }
    expect(fake.callCount).toBe(2);

    await calibrator.ingest(smallFrame(1.6), sourceSize);
    expect(fake.callCount).toBe(2);
  });

  it("still camera close behind back wall passes every recheck despite landmark jitter", async () => {
    const backCorner = project(
      { x: 0, y: SquashCourtGeometry.courtLengthM },
      closeBehindBackWallH
    );
    expect(backCorner.y - sourceSize.height).toBeGreaterThan(1000);

    const recheckCycles = 6;
    const jitter = makeNoise();
    const queue = [
      observation(closeBehindBackWallH),
      ...Array.from({ length: recheckCycles }, () =>
        observation(closeBehindBackWallH, { noise: () => 2 * jitter() })
      ),
    ];
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ queue }),
      undefined,
      { warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0, recheckWarmupFrames: 1 }
    );

    const lock = await calibrator.ingest(smallFrame(0.0), sourceSize);
    expect(lock.kind).toBe("locked");
    const held = fitOf(lock)!;

    for (let cycle = 1; cycle <= recheckCycles; cycle++) {
      const state = await calibrator.ingest(smallFrame(cycle * 1.5), sourceSize);
      expect(state.kind).toBe("locked");
      if (state.kind === "locked") {
        expect(state.fit.homography.equals(held.homography)).toBe(true);
      }
    }
  });

  it("close behind back wall camera shift is swapped after sustained divergence", async () => {
    const shift = Matrix3.fromColumns(
      { x: 1, y: 0, z: 0 },
      { x: 0, y: 1, z: 0 },
      { x: 48, y: 36, z: 1 }
    );
    const shiftedClose = shift.multiply(closeBehindBackWallH);
    const swapAfter = DEFAULT_CALIBRATOR_CONFIGURATION.recheckDivergenceFramesBeforeSwap;
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({
        queue: [
          observation(closeBehindBackWallH),
          ...Array.from({ length: swapAfter }, () => observation(shiftedClose)),
        ],
      }),
      undefined,
      { warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0, recheckWarmupFrames: 1 }
    );

    const lock = await calibrator.ingest(smallFrame(0.0), sourceSize);
    expect(lock.kind).toBe("locked");
    const held = fitOf(lock)!;

    for (let index = 1; index < swapAfter; index++) {
      const state = await calibrator.ingest(smallFrame(1.5 + index * 0.1), sourceSize);
      expect(state.kind).toBe("rechecking");
      if (state.kind === "rechecking") {
        expect(state.held.homography.equals(held.homography)).toBe(true);
      }
    }
    const swapped = await calibrator.ingest(
      smallFrame(1.5 + swapAfter * 0.1),
      sourceSize
    );
    expect(swapped.kind).toBe("locked");
    const moved = fitOf(swapped)!.homography.pixel(SquashCourtGeometry.tPointM);
    const expected = project(SquashCourtGeometry.tPointM, shiftedClose);
    expect(Math.abs(moved.x - expected.x)).toBeLessThanOrEqual(1);
    expect(Math.abs(moved.y - expected.y)).toBeLessThanOrEqual(1);
  });

  it("divergence is infinite when the held court is out of view", () => {
    const offFrame = new CourtHomography(
      Matrix3.fromColumns(
        { x: 175, y: 10, z: 0 },
        { x: 5, y: 80, z: 0.012 },
        { x: 5000, y: 200, z: 1 }
      )
    );
    expect(
      CourtCalibrator.inViewDivergencePx(offFrame, offFrame, sourceSize)
    ).toBe(Infinity);
  });

  it("occlusion keeps held lock then falls back after sustained loss", async () => {
    const fake = new FakeCourtKeypointDetector({ queue: [observation(trueH)] });
    const calibrator = new CourtCalibrator(fake, undefined, {
      warmupFrames: 1,
      lockHoldFrames: 1,
      recheckInterval: 1.0,
      recheckFailureFramesBeforeFallback: 3,
      recheckWarmupFrames: 1,
    });

    const lockA = await calibrator.ingest(smallFrame(0.0), sourceSize);
    const fitA = fitOf(lockA)!;

    for (const time of [1.5, 1.6]) {
      const state = await calibrator.ingest(smallFrame(time), sourceSize);
      expect(state.kind).toBe("rechecking");
      if (state.kind === "rechecking") {
        expect(state.held.homography.equals(fitA.homography)).toBe(true);
      }
    }

    const final = await calibrator.ingest(smallFrame(1.7), sourceSize);
    expect(final).toEqual({ kind: "fallbackRequired" });
  });

  it("initial convergence tolerates failures before fallback", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(clusteredH) }),
      undefined,
      {
        warmupFrames: 1,
        lockHoldFrames: 1,
        recheckInterval: 100,
        initialFailureFramesBeforeFallback: 3,
      }
    );

    expect((await calibrator.ingest(smallFrame(0.0), sourceSize)).kind).toBe("warmingUp");
    expect((await calibrator.ingest(smallFrame(0.1), sourceSize)).kind).toBe("warmingUp");
    expect(await calibrator.ingest(smallFrame(0.2), sourceSize)).toEqual({
      kind: "fallbackRequired",
    });
  });

  it("low confidence keypoints are gated out", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH, { confidence: 0.4 }) }),
      undefined,
      { warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 100 }
    );
    await calibrator.ingest(smallFrame(0.0), sourceSize);
    expect(calibrator.debugSnapshot().acceptedKeypoints).toBe(0);

    const calibrator2 = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH, { confidence: 0.6 }) }),
      undefined,
      { warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 100 }
    );
    const locked = await calibrator2.ingest(smallFrame(0.0), sourceSize);
    expect(qualityOf(locked)).toBe("full");
  });

  it("temporal outlier burst does not corrupt locked fit", async () => {
    const queue: (CourtKeypointObservation | null)[] = [];
    for (let index = 0; index < 20; index++) {
      queue.push(observation(trueH, { outlier: index >= 8 ? "t_point" : undefined }));
    }
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ queue }),
      undefined,
      { warmupFrames: 20, lockHoldFrames: 1, recheckInterval: 100 }
    );
    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 20; index++) {
      state = await calibrator.ingest(smallFrame(index * 0.1), sourceSize);
    }
    expect(qualityOf(state)).toBe("full");
    expect(fitOf(state)!.inliers).toContain("t_point");
    expect(fitOf(state)!.reprojectionErrorPx).toBeLessThan(3.0);
  });

  it("lock uses the refined fit when the refiner accepts it", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH) }),
      new ShiftingRefiner(true),
      { warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 100 }
    );
    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 5; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expectPixelMatches(state, trueH, 3);
    expect(calibrator.debugSnapshot().lineRefinement?.accepted).toBe(true);
  });

  it("lock keeps the network fit when the refiner rejects", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH) }),
      new ShiftingRefiner(false),
      { warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 100 }
    );
    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 5; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expectPixelMatches(state, trueH, 0);
    expect(calibrator.debugSnapshot().lineRefinement?.accepted).toBe(false);
  });

  it("lock keeps the network fit with fewer than five frame copies", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({ returning: observation(trueH) }),
      new ShiftingRefiner(true),
      { warmupFrames: 4, lockHoldFrames: 1, recheckInterval: 100 }
    );
    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 4; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expectPixelMatches(state, trueH, 0);
    expect(calibrator.debugSnapshot().lineRefinement?.reason).toBe("4 frames");
  });

  it("recheck swap locks on the refined new fit", async () => {
    const calibrator = new CourtCalibrator(
      new FakeCourtKeypointDetector({
        queue: [
          ...Array.from({ length: 5 }, () => observation(trueH)),
          ...Array.from({ length: 6 }, () => observation(shiftedH)),
        ],
      }),
      new ShiftingRefiner(true),
      {
        warmupFrames: 5,
        lockHoldFrames: 1,
        recheckInterval: 1,
        recheckWarmupFrames: 5,
        recheckDivergenceFramesBeforeSwap: 2,
      }
    );
    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 5; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expectPixelMatches(state, trueH, 3);

    for (let index = 7; index < 13; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expectPixelMatches(state, shiftedH, 3);
  });

  it("still camera stays locked on the refined fit when refinement moved it past recheck tolerance", async () => {
    const refinementBeyondTolerancePx = 60.0;
    const jitter = makeNoise();
    const detector = new FakeCourtKeypointDetector({
      queue: [
        ...Array.from({ length: 5 }, () => observation(trueH)),
        ...Array.from({ length: 80 }, () => observation(trueH, { noise: jitter })),
      ],
    });
    const calibrator = new CourtCalibrator(
      detector,
      new ShiftingRefiner(true, refinementBeyondTolerancePx),
      { warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 1, recheckWarmupFrames: 5 }
    );

    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 5; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expectPixelMatches(state, trueH, refinementBeyondTolerancePx);
    expect(state.kind).toBe("locked");
    const refined = fitOf(state)!;

    const run = await feed(calibrator, detector, 5, 60);
    expect(run.finishedRechecks).toBeGreaterThanOrEqual(5);
    for (const s of run.states) {
      expect(s.kind).toBe("locked");
      if (s.kind === "locked") {
        expect(s.fit.homography.equals(refined.homography)).toBe(true);
      }
    }
  });

  it("recheck after a swap compares with the new network fit", async () => {
    const refinementBeyondTolerancePx = 60.0;
    const jitter = makeNoise();
    const swapAfter = 2;
    const detector = new FakeCourtKeypointDetector({
      queue: [
        ...Array.from({ length: 5 }, () => observation(trueH)),
        ...Array.from({ length: 80 }, () => observation(shiftedH, { noise: jitter })),
      ],
    });
    const calibrator = new CourtCalibrator(
      detector,
      new ShiftingRefiner(true, refinementBeyondTolerancePx),
      {
        warmupFrames: 5,
        lockHoldFrames: 1,
        recheckInterval: 1,
        recheckWarmupFrames: 5,
        recheckDivergenceFramesBeforeSwap: swapAfter,
      }
    );

    let state: CourtCalibrationState = { kind: "idle" };
    for (let index = 0; index < 5; index++) {
      state = await calibrator.ingest(fullSizeFrame(index), sourceSize);
    }
    expect(state.kind).toBe("locked");
    const first = fitOf(state)!;

    const moved = await feed(calibrator, detector, 5, 11 + swapAfter);
    const beforeDivergent = moved.states[moved.states.length - 1 - swapAfter]!;
    expect(beforeDivergent.kind).toBe("locked");
    if (beforeDivergent.kind === "locked") {
      expect(beforeDivergent.fit.homography.equals(first.homography)).toBe(true);
    }
    const lastRecheck = moved.states[moved.states.length - 2]!;
    expect(lastRecheck.kind).toBe("rechecking");
    if (lastRecheck.kind === "rechecking") {
      expect(lastRecheck.held.homography.equals(first.homography)).toBe(true);
    }

    const swappedState = moved.states[moved.states.length - 1]!;
    expect(swappedState.kind).toBe("locked");
    const swapped = fitOf(swappedState)!;
    expect(
      Math.abs(
        swapped.homography.pixel({ x: 3.2, y: 5.44 }).x -
          (project({ x: 3.2, y: 5.44 }, shiftedH).x + refinementBeyondTolerancePx)
      )
    ).toBeLessThanOrEqual(2);

    const after = await feed(calibrator, detector, 11 + swapAfter, 70);
    expect(after.finishedRechecks).toBeGreaterThanOrEqual(5);
    for (const s of after.states) {
      expect(s.kind).toBe("locked");
      if (s.kind === "locked") {
        expect(s.fit.homography.equals(swapped.homography)).toBe(true);
      }
    }
  });
});
