# Agent notes

Read `GLOSSARY.md` before you name anything, and use its terms. Read `docs/adr/` before you make an architecture decision. An ADR records a decision that is easy to undo by accident.

## Rules from the ADRs

- All analysis runs on the iPhone. Do not add a server, an upload path, or a network dependency for analysis (ADR 0001).
- Do not add Ultralytics code or weights, or any other GPL or AGPL dependency (ADR 0003).
- Recognize the player who owns the phone ("You") by clothing and body, never by face (ADR 0005).
- Train only on consented, Creative Commons, or permitted footage (ADR 0006).

## Architecture

The live vision engine has one path from capture to coaching, and Court capture and Swing Studio share it:

- `LiveCamera` and `CaptureProfile` capture frames.
- `FrameDistributor` and `FrameTap` fan frames out to the analysis stages.
- `LiveVisionEngine` and `LiveVisionState` run the court or swing lens.
- `CoachingDirector`, `CueGovernor`, and `MetricConceptMap` turn metrics into Cues.
- `LiveOverlayProjection` is the only place that converts between pixel and view coordinates.

Court geometry lives in `SquashCourtGeometry`, `CourtHomography`, and `CourtCalibrator`. After a Recording, `CourtReviewReport` holds the per-player movement metrics and the ranked Findings, each linked to a Concept.

The static web client in `web/` ports the Court Lock pipeline (`web/src/court/`), `LiveOverlayProjection`, and Recording flow to TypeScript and runs the ONNX court model in a Web Worker (ADR 0008).

The Xcode project uses explicit file references. When you add or delete a file, update `RallyIQ.xcodeproj/project.pbxproj`, including the Copy Bundle Resources phase for resources.

## Verify a change

```sh
scripts/test-ios              # must report Passed with 0 failures
scripts/check-publishable     # must report 0 violations
```

For the Python tools in `training/court`:

```sh
cd training/court && uv run --python 3.12 --with numpy --with pillow --with pytest pytest -q tests
```

For the web client in `web/`:

```sh
cd web && npm run typecheck && npm test && npm run build
cd web && npm run e2e         # Playwright end-to-end test (needs fixtures in web/.cache/fixtures)
```

If `xcodebuild` fails for simulator reasons and XcodeBuildMCP is available, run `session_show_defaults`, then `session_set_defaults` with the project, scheme, and simulator, then `test_sim`.

## Never commit

Video, audio, images of people, model weights, App Store Connect keys, signing material, absolute local paths, or the names of real people. `scripts/check-publishable` catches most of these, but not all.
