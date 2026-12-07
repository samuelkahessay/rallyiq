# Court keypoint model: our own network, trained only on data we may use, weights outside git

The court keypoint model that gives an automatic Court Lock is a small heatmap network written for this project (`training/court/court_net.py`) and trained from scratch. It uses no pretrained backbone, so the weights carry no third-party license and no unknown training data. It is trained on synthetic courts rendered from the known court geometry, with CC0 photo textures, plus real footage that ADR 0006 permits: self-recorded, consented, or CC BY. Public videos under a standard license are used only in the evaluation set, which the repository stores as video IDs, timestamps and labels (`training/court/eval/`).

The trained weights are not committed. They are published on Hugging Face (`skahessay/squash-court-keypoint-s`, Apache-2.0) in Core ML, ONNX, TensorFlow Lite and safetensors. `scripts/fetch-court-model` downloads a pinned version, checks its hash, and writes `RallyIQ/Resources/CourtKeypointModel.mlpackage`, which git ignores; Xcode Cloud runs it after cloning. A build phase compiles the package into the app when it is present. A build without the package still works and falls back to manual Court Lock. The app accepts a model only if its metadata names the `heatmap-v1` contract and the frozen landmark order.

## Considered Options

- A pretrained backbone (ImageNet, COCO, or a foundation model): better accuracy for the same data, but the weights would inherit a license and a training set we cannot audit.
- A classical line detector with no model: nothing to train or distribute, but it does not cope with glass reflections, occluding players, and courts whose lines are not red.
- Committing the weights: simpler builds, but binary weights do not belong in git history and cannot be reviewed.

## Consequences

- Every source of real training footage must be recorded with its license before it is used. A model trained on footage outside ADR 0006 cannot be untrained.
- A release build downloads the model at build time, so it depends on Hugging Face being reachable. Shipping a new model means publishing it and changing the version and hash in `scripts/fetch-court-model`.
- Accuracy depends on how realistic the synthetic renderer is, so the renderer is part of the model.
