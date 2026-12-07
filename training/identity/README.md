# Player identity replay

`RallyIQTests/PlayerIdentityReplayTests.swift` replays recorded match footage through the app's player pipeline and counts how often a slot stops following its Player. It runs each clip twice, with the clothing signature as shipped and with it removed, so the two runs show what the signature adds.

## Clip layout

One directory per clip, all under one root:

- `f0001.jpg`, `f0002.jpg`, ...: consecutive frames one court tick (0.18 s) apart, 1920×1080.
- `cal.json`: the court, as `landmarks_px` in frame pixels (the layout `training/court` uses).
- `poses.json`: Vision's body poses for every frame, written by `cache_poses.swift`.
- `labels.json`: hand labels, described below.

Keep clips outside the repository. They show people.

### Make a clip

Cut about 60 s at the court cadence with input seeking:

```sh
ffmpeg -ss <start s> -i <recording> -t 60.1 -vf "fps=50/9,scale=1920:1080:flags=area" \
  -frames:v 334 -q:v 2 <clip>/f%04d.jpg
```

The iOS Simulator cannot run Vision's body-pose request, so run it once on a Mac and cache the joints:

```sh
swift training/identity/cache_poses.swift <clip>...
```

The test feeds the cached poses to `VisionCourtPlayerDetector.detections(from:in:sourceSize:)`, which maps them and samples each Player's clothing from the frame as the app does.

### Labels

```json
{"frames": {"f0001.jpg": [{"id": "A", "feet": [812.0, 704.5]}, {"id": "B", "feet": [1203.0, 690.0], "uncertain": true}]}}
```

A and B are fixed by what each Player wears at the start of the clip. A labeled frame lists every Player visible on it, with the feet in frame pixels. Mark a Player `uncertain` when you cannot place their feet or tell who they are. The scorer skips uncertain Players. Leave a frame out when you cannot label it at all. Label at least every fifth frame, and every frame within 2 s of a crossing or an occlusion.

## Run

```sh
TEST_RUNNER_RALLYIQ_IDENTITY_CLIPS=<clips root> TEST_RUNNER_RALLYIQ_IDENTITY_REPLAY_OUT="$PWD"/replay \
  xcodebuild test -project RallyIQ.xcodeproj -scheme RallyIQ \
  -destination "platform=iOS Simulator,name=iPhone 17 Pro" -parallel-testing-enabled NO \
  -only-testing:RallyIQTests/PlayerIdentityReplayTests
```

Without the variable, the test skips. The test prints `IDENTITY-REPLAY` lines per clip and setting, and writes every tick's detections and slots to a JSON report. With parallel testing on, the printed lines do not reach the xcodebuild log.

## Scoring

`PlayerIdentityScorer` maps the labeled feet onto the court through `cal.json`. It matches slots to labeled Players one to one, within 0.75 m.

- **Swap**: a labeled frame on which a measured slot has moved to the other Player. A coasting slot holds a prediction, follows nobody, and does not count. Swapping back counts again. A swap is flagged when the tracker raised `identityUncertain` since the previous labeled frame.
- **Missing**: a labeled frame on which a labeled Player has no slot, coasting or not, within the gate.
- **Uncertain**: ticks on which the tracker raised `identityUncertain`.

The report line also gives the median clothing distance between the two Players: the tracker's own signature distance, on ticks where both Players are detected more than 1.5 m apart. Appearance carries no weight below 0.25 and full weight from 0.5.
