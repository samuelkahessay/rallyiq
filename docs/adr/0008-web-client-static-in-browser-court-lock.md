# The web client is a static site that runs the court model in the browser

Friends can record a match with automatic Court Lock by opening a link on a phone without installing the iOS app. The web client (`web/`) is a static bundle that runs the same court keypoint model (`model.onnx` from ADR 0007) in the browser using ONNX Runtime Web (WASM SIMD in a dedicated Web Worker), streams recorded video chunks directly to the Origin Private File System, and saves video and Court Lock data locally. This extends ADR 0001's no-server, no-upload rule to the web: no video leaves the phone, and at runtime the page makes no requests to any third-party origin.

The Court Lock pipeline — geometry, homography solver, heatmap decode, calibrator state machine, spaced-frame median, and line refiner — is ported to pure TypeScript modules parallel to the Swift implementation and verified against the same unit tests. `web/scripts/fetch-court-model.mjs` mirrors `scripts/fetch-court-model` from ADR 0007 by downloading the pinned ONNX weights and verifying their SHA-256 and `heatmap-v1` contract at build time into a git-ignored directory.

## Considered Options

- Sending frames or video to a server for Court Lock: avoids shipping the ONNX model and WASM runtime to the browser, but breaks ADR 0001, requires running a server, and uploads private footage.
- Waiting for TestFlight or App Store distribution only: avoids maintaining a second client, but prevents friends on iPhone or Android from recording a match from a link without installing an app.
- Multi-threaded WASM with cross-origin isolation headers: faster per-frame inference on desktop, but adds COOP/COEP deployment constraints that are unnecessary when single-threaded SIMD already locks in a few seconds.

## Consequences

- The static build serves the ONNX model (~7 MB) and ONNX Runtime WASM binary (~15 MB) from the same origin. Their file names carry no hash, so the browser revalidates them on each visit.
- Browser builds without the model (or where WebAssembly fails to load) still record video, falling back to "Court not locked" just as the iOS app degrades without the bundled Core ML package.
- Changes to the Court Lock pipeline or the `heatmap-v1` contract must be kept in step between `RallyIQ/` and `web/src/court/`.
