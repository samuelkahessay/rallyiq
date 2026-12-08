# RallyIQ Web Client

Static mobile-first web client for automatic Court Lock and match Recording in a phone browser. Everything runs locally on the phone: the court keypoint model runs in a Web Worker via ONNX Runtime Web (single-threaded WASM SIMD), video chunks stream into the Origin Private File System (OPFS), and the page makes no runtime requests to any third-party origin.

## Setup and run

Requires Node 20+ and npm.

```sh
npm install
npm run dev          # downloads model.onnx, copies ORT wasm, starts Vite on http://localhost:5173
npm run dev:https    # starts HTTPS dev server on LAN for testing from a phone
npm run build        # downloads model.onnx, copies ORT wasm, type-checks, builds static dist/
```

## Model fetch script

`scripts/fetch-court-model.mjs` mirrors `scripts/fetch-court-model` for iOS. It downloads the pinned `model.onnx`, `config.json`, and `SHA256SUMS` from Hugging Face (`skahessay/squash-court-keypoint-s`, tag `v0.1`), verifies the SHA-256 checksum and the `heatmap-v1` contract and 10-landmark order, and writes the files into `public/models/` (git-ignored). `scripts/copy-ort-wasm.mjs` copies the `onnxruntime-web` SIMD `.wasm` and `.mjs` runtime files from `node_modules` into `public/ort/` (git-ignored) so nothing is fetched from a CDN at runtime.

Both scripts run automatically before `dev`, `dev:https`, and `build`.

## Test

```sh
npm run typecheck    # strict TypeScript check
npm test             # Vitest unit tests (ported Swift tests + model-in-the-loop when fixtures exist)
npm run e2e          # Playwright Chromium end-to-end test with synthetic fake camera
```

The model-in-the-loop test (`tests/modelInTheLoop.test.ts`) and `npm run e2e` read synthetic 1920×1080 court frames and a `.y4m` video from `.cache/fixtures/` (git-ignored). Render them from the repository root with:

```sh
uv run --python 3.12 --with numpy --with pillow python training/court/render_web_fixtures.py --out web/.cache/fixtures
```

If the model or fixtures are absent, `tests/modelInTheLoop.test.ts` skips with a message instead of failing.

## Deployment

`vercel.json` configures static hosting with `web/` as the project root: immutable caching for the hashed files in `/assets/`, revalidation on every visit for `/models/` and `/ort/` (their names carry no hash, so a long cache would pin an old model or runtime), and `Permissions-Policy: camera=(self), microphone=(self)`.
