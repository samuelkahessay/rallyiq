import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { describe, expect, it } from "vitest";
import {
  type CalibrationLandmark,
  type CameraFrame,
  CourtCalibrator,
  CourtHomographySolver,
  CourtLineRefiner,
  LANDMARK_ORDER,
  SquashCourtGeometry,
} from "../src/court";
import { OnnxCourtKeypointDetector } from "../src/worker/onnxCourtDetector";

const MODEL_PATH = path.resolve(__dirname, "../public/models/model.onnx");
const CONFIG_PATH = path.resolve(__dirname, "../public/models/config.json");
const ORT_DIR = path.resolve(__dirname, "../public/ort");
const FIXTURE_MANIFEST = path.resolve(
  __dirname,
  "../.cache/fixtures/manifest.json"
);

const hasModel = fs.existsSync(MODEL_PATH) && fs.existsSync(ORT_DIR);
const hasFixtures = fs.existsSync(FIXTURE_MANIFEST);

if (!hasModel) {
  console.warn(
    `[modelInTheLoop] Skipping: model or ORT wasm absent (${MODEL_PATH}). Run 'npm run prepare-assets'.`
  );
} else if (!hasFixtures) {
  console.warn(
    `[modelInTheLoop] Skipping: synthetic fixtures absent (${FIXTURE_MANIFEST}). Render them with training/court/render_web_fixtures.py.`
  );
}

interface FixtureManifest {
  readonly width: number;
  readonly height: number;
  readonly landmarks_px: Record<CalibrationLandmark, [number, number] | null>;
  readonly frames: readonly string[];
}

describe("Model in the loop (real model.onnx + synthetic 1080p court)", () => {
  const runOrSkip = hasModel && hasFixtures ? it : it.skip;

  runOrSkip(
    "locks onto a 1920x1080 synthetic court with floor landmarks close to ground truth",
    async () => {
      const manifest = JSON.parse(
        fs.readFileSync(FIXTURE_MANIFEST, "utf8")
      ) as FixtureManifest;
      const fixtureDir = path.dirname(FIXTURE_MANIFEST);
      const rgbFrames = manifest.frames.map(
        (name) => new Uint8Array(fs.readFileSync(path.join(fixtureDir, name)))
      );

      const modelBytes = new Uint8Array(fs.readFileSync(MODEL_PATH));
      const config = fs.existsSync(CONFIG_PATH)
        ? JSON.parse(fs.readFileSync(CONFIG_PATH, "utf8"))
        : null;

      const detector = await OnnxCourtKeypointDetector.create({
        modelBytes,
        ortWasmPath: `${pathToFileURL(ORT_DIR).href}/`,
        config,
      });

      expect(detector.isAvailable, detector.loadError ?? "").toBe(true);
      expect(detector.modelInputSize).toBe(480);

      try {
        const calibrator = new CourtCalibrator(detector, new CourtLineRefiner(), {
          warmupFrames: rgbFrames.length,
          lockHoldFrames: 2,
          recheckInterval: 100,
        });

        const sourceSize = { width: manifest.width, height: manifest.height };
        let state = calibrator.currentState();
        const inferenceTimes: number[] = [];

        // Feed frames 0.4 s apart so CourtLineFrames keeps all copies (>= 5) for line refinement.
        const totalSteps = rgbFrames.length + 1;
        for (let step = 0; step < totalSteps; step++) {
          const rgb = rgbFrames[step % rgbFrames.length]!;
          const frame: CameraFrame = {
            width: manifest.width,
            height: manifest.height,
            time: step * 0.4,
            rgb,
          };
          state = await calibrator.ingest(frame, sourceSize);
          if (detector.lastInferenceMs !== null) {
            inferenceTimes.push(detector.lastInferenceMs);
          }
        }

        expect(state.kind).toBe("locked");
        if (state.kind !== "locked") return;

        const fit = state.fit;
        expect(fit.quality).toBe("full");

        // Build ground-truth homography from the renderer's exact floor landmarks.
        const truthPx: Partial<
          Record<CalibrationLandmark, { x: number; y: number }>
        > = {};
        for (const name of LANDMARK_ORDER) {
          const pt = manifest.landmarks_px[name];
          if (pt) truthPx[name] = { x: pt[0], y: pt[1] };
        }
        const truthFit = CourtHomographySolver.fit(truthPx);
        expect(truthFit).not.toBeNull();

        const pixelErrors: number[] = [];
        const floorErrorsCm: number[] = [];
        for (const name of LANDMARK_ORDER) {
          const expectedPx = truthPx[name];
          const expectedM = SquashCourtGeometry.courtMeters(name);
          if (!expectedPx || !expectedM) continue;
          const predictedPx = fit.homography.pixel(expectedM);
          pixelErrors.push(
            Math.hypot(predictedPx.x - expectedPx.x, predictedPx.y - expectedPx.y)
          );
          const predictedOnTruthFloor = truthFit!.homography.courtMeters(predictedPx);
          floorErrorsCm.push(
            Math.hypot(
              predictedOnTruthFloor.x - expectedM.x,
              predictedOnTruthFloor.y - expectedM.y
            ) * 100
          );
        }

        const medianPx = [...pixelErrors].sort((a, b) => a - b)[
          Math.floor(pixelErrors.length / 2)
        ]!;
        const maxPx = Math.max(...pixelErrors);
        const medianCm = [...floorErrorsCm].sort((a, b) => a - b)[
          Math.floor(floorErrorsCm.length / 2)
        ]!;
        const maxCm = Math.max(...floorErrorsCm);
        const avgInferMs =
          inferenceTimes.reduce((a, b) => a + b, 0) / inferenceTimes.length;
        const refinement = calibrator.debugSnapshot().lineRefinement;

        console.log(
          `[modelInTheLoop] locked (${fit.inliers.length}/10 inliers), ` +
            `refiner=${refinement?.accepted ? "accepted" : `rejected (${refinement?.reason})`}, ` +
            `landmark error median=${medianPx.toFixed(2)}px max=${maxPx.toFixed(2)}px, ` +
            `floor error median=${medianCm.toFixed(2)}cm max=${maxCm.toFixed(2)}cm, ` +
            `avg inference=${avgInferMs.toFixed(1)}ms`
        );

        expect(medianPx).toBeLessThan(15);
        expect(maxPx).toBeLessThan(30);
        expect(medianCm).toBeLessThan(10);
      } finally {
        await detector.dispose();
      }
    },
    60_000
  );
});
