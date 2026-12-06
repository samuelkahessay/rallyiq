# All analysis runs on the iPhone; there is no server

Analysis used to run on a Fly.io backend running a separate Python analyzer. We dropped the server: Recordings are analysed live on the phone, Imports are analysed on the phone after the fact, and Python survives only for training and evaluating models. The reasons are a two-minute report target that rules out uploading 45 minutes of video, private footage never leaving the device, open-source users having no shared server to depend on, and a sole maintainer with no time to run one. Live Analysis on a Recording needs an iPhone 15 Pro or newer; older phones analyse after filming stops.

## Consequences

- Every model must run in Core ML within the phone's thermal and battery budget, which limits model size.
- Players cannot contribute footage from inside the app; the open dataset is curated by hand.
