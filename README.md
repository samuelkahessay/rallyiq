# RallyIQ

RallyIQ is an iPhone app for squash players who record their own matches. You prop the phone up behind the back wall and record. The goal is for RallyIQ to track both players on the phone while you play and show a review when you stop.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset=".github/readme/court-lock-still.jpg">
  <img src=".github/readme/court-lock.svg" width="100%" alt="Ten landmarks settle on the floor lines of a squash court seen from behind the back wall, then the lines lock and map onto a court plan.">
</picture>

*An illustration of Court Lock, drawn from the court geometry in the app. It is not app footage.*

Everything runs on the iPhone. RallyIQ has no server and no accounts, and your video never leaves the phone.

## Status

RallyIQ is not on the App Store yet. The current build has these limitations:

- Court Lock is automatic when the court model is installed: the app finds the court lines while you record. Run `scripts/fetch-court-model` before you build. Without the model, Court Lock is manual: after recording, you tap 10 court floor landmarks on a paused frame.
- Movement stats (distance from the T, return to the T, court coverage) are measured only while Court Lock holds during recording, so they need the court model.
- The court model's accuracy has been measured on recorded footage with the training tools. Automatic Court Lock and movement stats have not yet been tested live on an iPhone.
- Swing Studio works: it detects your swings live and gives spoken Cues.
- Rally detection, scoring, and ball tracking are not built yet.

The plan, in order:

1. Build an evaluation set from courts that the models never train on.
2. Retrain the court keypoint model so that Court Lock is automatic. Version 0.1 is done; it is published at https://huggingface.co/skahessay/squash-court-keypoint-s in Core ML, ONNX, TensorFlow Lite and safetensors.
3. Run Live Analysis for a full 45-minute match on an iPhone 15 Pro without throttling.
4. Detect Rallies, Serves, and the Score.
5. Build the Replay and the Findings.
6. Release on the App Store.

## What is in this repository

| Path | Contents |
|---|---|
| `RallyIQ/` | The SwiftUI app: capture, on-device vision, Sessions, Swing Studio |
| `RallyIQTests/` | Unit tests |
| `Packages/SyncKit/` | iCloud sync for Sessions and Swing Studio data |
| `web/` | Static mobile web client for automatic Court Lock and Recording in the browser |
| `training/` | Python tools that build training data for the on-device models, and train and evaluate them |
| `docs/adr/` | Architecture decisions and the reasons for them |
| `GLOSSARY.md` | The domain terms used in code and in the app |

## Models

The app's models are trained from scratch with the tools in `training/` and published on Hugging Face under Apache-2.0. The weights are not in this repository.

| Model | What it does | Formats | Where |
|---|---|---|---|
| Court keypoints, small (v0.1) | Finds the 10 floor landmarks of a squash court for automatic Court Lock. Floor error 3.9 cm median on held-out recordings, 0.3–2.7 cm after the app's line refinement. | Core ML, ONNX, TensorFlow Lite, safetensors | [huggingface.co/skahessay/squash-court-keypoint-s](https://huggingface.co/skahessay/squash-court-keypoint-s) |

`scripts/fetch-court-model` downloads the pinned version into the app. The ball detector in `training/ball/` is not published yet.

## Build and test

You need Xcode 27 or later. The app targets iOS 26.

```sh
scripts/fetch-court-model      # download the court model, for automatic Court Lock
open RallyIQ.xcodeproj         # set your own signing team to run on a device
scripts/test-ios               # build and run the unit tests on a simulator
```

## Web client

`web/` is a static site that runs the same ONNX court keypoint model in a mobile browser for automatic Court Lock and Recording, with no server and no upload (see `docs/adr/0008-web-client-static-in-browser-court-lock.md`). Video chunks stream to the Origin Private File System so long matches stay out of memory, and Recordings can be saved with their Court Lock JSON sidecar.

```sh
cd web
npm install
npm run dev:https              # HTTPS dev server on your LAN for testing on a phone
npm run build                  # fetches the pinned ONNX model and builds static web/dist/
npm test                       # ported Court Lock unit tests
```

## Contributing

Read `CONTRIBUTING.md`. Footage contributions follow the data policy in `docs/adr/0006-data-sourcing.md`.

## License

The code is Apache-2.0 (see `LICENSE`). The RallyIQ name and icon are not covered by the license (see `TRADEMARKS.md`).
