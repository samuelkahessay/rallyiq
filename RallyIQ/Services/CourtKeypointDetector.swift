import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Vision

/// One detected court keypoint in the shared normalized, top-left-origin convention
/// (x, y in 0...1, +y down — matching `PlanarVector`/`RacquetDetection`), so it drops straight
/// into the overlay/homography math without a coordinate-space mismatch.
///
/// Crucially these are **normalized**, not pixels: the detector has no resolution context of its
/// own (Vision works in 0...1). `CourtCalibrator` de-normalizes against the live `sourceSize`
/// before feeding `CourtHomographySolver.fit`, which expects pixel `CourtPoint`s.
struct CourtKeypoint: Sendable, Equatable {
    var position: PlanarVector
    var confidence: Double
}

/// The court keypoints found in a single frame, keyed by `CalibrationLandmark`. The same 10
/// landmarks the manual tap flow already uses (`CalibrationDraft.landmarksPx`), so one homography
/// path serves both manual and auto calibration.
struct CourtKeypointObservation: Sendable, Equatable {
    var keypoints: [CalibrationLandmark: CourtKeypoint]
}

/// YOLO's pose export was trained on square letterboxed inputs, not stretched frames. This helper
/// captures that geometry so preprocessing and decode share one coordinate transform.
struct CourtKeypointLetterboxGeometry: Sendable, Equatable {
    var sourceSize: CGSize
    var modelInputSize: Double
    var scale: Double
    var scaledSize: CGSize
    var paddingX: Double
    var paddingY: Double

    init(sourceSize: CGSize, modelInputSize: Double) {
        self.sourceSize = sourceSize
        self.modelInputSize = modelInputSize
        let width = max(Double(sourceSize.width), 1)
        let height = max(Double(sourceSize.height), 1)
        self.scale = min(modelInputSize / width, modelInputSize / height)
        self.scaledSize = CGSize(width: width * scale, height: height * scale)
        self.paddingX = (modelInputSize - scaledSize.width) / 2
        self.paddingY = (modelInputSize - scaledSize.height) / 2
    }

    /// Maps a model-input-space point back to source-normalized coordinates, or nil when the point
    /// sits in the letterbox pad band. The pad is synthetic gray with no image content, so a
    /// keypoint there is a model hallucination — clamping it would fabricate a confident edge
    /// landmark and skew the homography. Within ~2 model pixels of the content edge the point is
    /// clamped instead, since quantization can nudge a genuine edge landmark fractionally outside.
    func sourceNormalizedPoint(modelX: Double, modelY: Double) -> PlanarVector? {
        let normalizedX = (modelX - paddingX) / scale / max(Double(sourceSize.width), 1)
        let normalizedY = (modelY - paddingY) / scale / max(Double(sourceSize.height), 1)
        // 2 model pixels expressed in the normalized source space: Δmodel / scale / sourceDim
        // == Δmodel / scaledDim.
        let toleranceX = 2 / max(Double(scaledSize.width), 1)
        let toleranceY = 2 / max(Double(scaledSize.height), 1)
        guard normalizedX >= -toleranceX, normalizedX <= 1 + toleranceX,
              normalizedY >= -toleranceY, normalizedY <= 1 + toleranceY else {
            return nil
        }
        return PlanarVector(
            x: min(max(normalizedX, 0), 1),
            y: min(max(normalizedY, 0), 1)
        )
    }
}

/// Seam over the on-device court-keypoint detector so `CourtCalibrator` can be unit-tested with a
/// fake and the Vision / Core ML implementation stays isolated in one file. Mirrors
/// `RacquetDetecting`. Returns the court keypoints of the most confident court instance, or nil
/// when the model is absent or nothing clears threshold.
protocol CourtKeypointDetecting: Sendable {
    func detect(in frame: CameraFrame) async throws -> CourtKeypointObservation?
}

/// Core ML keypoint detector for the court. A YOLO-pose model with a single `court`
/// instance and 10 keypoints in a frozen channel order is loaded by a stable resource name. If the
/// compiled model is absent from the bundle, `detect` returns nil so calibration degrades
/// gracefully to the manual tap flow rather than crashing — which lets the app build and ship
/// before the model exists.
///
/// `VNCoreMLModel` is immutable and safe for concurrent inference, so the model is loaded once and
/// a fresh `VNCoreMLRequest` is created per call — no mutable request state is shared, keeping the
/// detector safe to call from a calibration actor under Swift 6 strict concurrency.
final class VisionCourtKeypointDetector: CourtKeypointDetecting, @unchecked Sendable {
    private let model: VNCoreMLModel?
    private let minimumKeypointConfidence: Double
    /// Side length the model actually declares as its square image input — read from the loaded
    /// model at init, not trusted from a hardcoded default — and used to normalize the raw
    /// YOLO-pose pixel coordinates back to the source frame after letterbox inversion.
    private let modelInputSize: Double
    private let ciContext: CIContext
    private let pixelBufferPool: CVPixelBufferPool?

    init(
        modelName: String = "CourtKeypointModel",
        minimumKeypointConfidence: Double = 0.30,
        expectedModelInputSize: Double = 480  // fallback only when no model is bundled (v1 = 480)
    ) {
        self.minimumKeypointConfidence = minimumKeypointConfidence
        self.ciContext = CIContext()
        // Read the model's real input side and keypoint contract at load rather than trusting a
        // hardcoded 480: a blind .mlpackage re-export at another imgsz would silently mis-scale
        // every keypoint, and a retrain that changed the keypoint count/class would silently
        // mis-map them. On any mismatch we drop the model so calibration degrades to the
        // manual tap flow instead of emitting garbage.
        if let loaded = Self.loadValidatedModel(named: modelName) {
            self.model = loaded.model
            self.modelInputSize = loaded.inputSize
        } else {
            self.model = nil
            self.modelInputSize = expectedModelInputSize
        }
        var pool: CVPixelBufferPool?
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: Int(self.modelInputSize),
            kCVPixelBufferHeightKey as String: Int(self.modelInputSize),
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &pool)
        self.pixelBufferPool = pool
    }

    /// Whether a model is actually loaded — lets callers skip detection work when it isn't.
    var isAvailable: Bool { model != nil }

    /// The frozen court-keypoint channel order. **Must byte-match** the training
    /// `court_keypoints.yaml` keypoint order (training/court) — a reorder silently maps,
    /// e.g., `tPoint → frontRight`. This is the geometric order, which is
    /// deliberately *not* `CalibrationLandmark.allCases` order (that one is alphabetical).
    static let landmarkOrder: [CalibrationLandmark] = [
        .frontLeft, .frontRight, .shortLeftWall, .shortLeftOuter, .tPoint,
        .shortRightOuter, .shortRightWall, .serviceLeftRear, .serviceCenterRear, .serviceRightRear,
    ]

    /// Stable fingerprint of the frozen channel order above. Pinned by a unit test so an accidental
    /// reorder of `landmarkOrder` — which silently remaps keypoints under the wrong labels — fails
    /// CI instead of shipping.
    static var landmarkOrderFingerprint: String {
        landmarkOrder.map(\.rawValue).joined(separator: ",")
    }

    // MARK: - Model contract validation

    /// Loads the compiled model and enforces its input + keypoint contract before use. Returns the
    /// Vision model and its real square input side, or nil when the model is absent or violates the
    /// contract — the caller then degrades to the manual tap flow.
    private static func loadValidatedModel(
        named name: String,
        bundle: Bundle = .main
    ) -> (model: VNCoreMLModel, inputSize: Double)? {
        guard let url = bundle.url(forResource: name, withExtension: "mlmodelc"),
              let core = try? MLModel(contentsOf: url) else { return nil }
        let description = core.modelDescription
        guard let inputSize = validatedInputSize(from: description),
              isPoseContractCompatible(metadata: description.metadata) else {
            return nil
        }
        guard let vision = try? VNCoreMLModel(for: core) else { return nil }
        return (vision, inputSize)
    }

    /// The model's real square image-input side, or nil when it has no square image input.
    /// Reading it from the model is what stops us trusting a stale hardcoded imgsz after a re-export.
    static func validatedInputSize(from description: MLModelDescription) -> Double? {
        guard let constraint = description.inputDescriptionsByName.values
            .first(where: { $0.type == .image })?.imageConstraint else { return nil }
        return validatedSquareInputSize(
            pixelsWide: constraint.pixelsWide,
            pixelsHigh: constraint.pixelsHigh
        )
    }

    /// Pure square-input check, split out so it is unit-testable without a real model.
    static func validatedSquareInputSize(pixelsWide: Int, pixelsHigh: Int) -> Double? {
        guard pixelsWide > 0, pixelsWide == pixelsHigh else { return nil }
        return Double(pixelsWide)
    }

    /// Reads the ultralytics `kpt_shape` / `names` metadata and checks it against the frozen court
    /// contract. Delegates to the pure `isPoseMetadataCompatible` for unit testing.
    static func isPoseContractCompatible(metadata: [MLModelMetadataKey: Any]) -> Bool {
        let creatorDefined = metadata[.creatorDefinedKey] as? [String: String]
        return isPoseMetadataCompatible(
            kptShape: creatorDefined?["kpt_shape"],
            names: creatorDefined?["names"]
        )
    }

    /// Validates ultralytics pose metadata against the frozen contract: a `[10, 3]` kpt_shape and a
    /// single class named `court`. Absent/unparseable metadata is treated as compatible (older or
    /// non-ultralytics exports can't be asserted from here — the exact channel-count check in
    /// `decodeKeypoints` and the pinned `landmarkOrderFingerprint` remain the primary guards);
    /// present-but-wrong metadata fails so a retrain that changed the count/class degrades to the
    /// manual flow instead of silently mis-mapping keypoints.
    static func isPoseMetadataCompatible(kptShape: String?, names: String?) -> Bool {
        if let kptShape, let parsed = parseIntList(kptShape) {
            guard parsed == [landmarkOrder.count, 3] else { return false }
        }
        if let names, let classNames = parseClassNames(names) {
            guard classNames == ["court"] else { return false }
        }
        return true
    }

    /// Parses an ultralytics-style int list like `"[10, 3]"`.
    private static func parseIntList(_ raw: String) -> [Int]? {
        let inner = raw.trimmingCharacters(in: CharacterSet(charactersIn: "[] "))
        guard !inner.isEmpty else { return nil }
        let parts = inner.split(separator: ",").map { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard parts.allSatisfy({ $0 != nil }) else { return nil }
        return parts.compactMap { $0 }
    }

    /// Parses an ultralytics-style class map like `"{0: 'court'}"` into ordered class names.
    private static func parseClassNames(_ raw: String) -> [String]? {
        let inner = raw.trimmingCharacters(in: CharacterSet(charactersIn: "{} "))
        guard !inner.isEmpty else { return nil }
        var names: [String] = []
        for entry in inner.split(separator: ",") {
            let sides = entry.split(separator: ":", maxSplits: 1)
            guard sides.count == 2 else { return nil }
            names.append(sides[1].trimmingCharacters(in: CharacterSet(charactersIn: " '\"")))
        }
        return names
    }

    func detect(in frame: CameraFrame) async throws -> CourtKeypointObservation? {
        guard let model else { return nil }
        // Letterbox geometry and the reported normalized space are both computed from the ORIENTED
        // extent: `CourtCalibrator` de-normalizes against a display-oriented `sourceSize`, so a
        // .right frame must be measured with its dimensions swapped, not from the raw buffer.
        let orientedImage = Self.orientedImage(for: frame)
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: orientedImage.extent.size,
            modelInputSize: modelInputSize
        )
        guard let inputBuffer = makeLetterboxedPixelBuffer(from: orientedImage, geometry: geometry) else {
            return nil
        }

        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = .scaleFill

        // The input buffer is already display-oriented and letterboxed, so the handler sees .up.
        let handler = VNImageRequestHandler(cvPixelBuffer: inputBuffer, orientation: .up)
        try handler.perform([request])

        return Self.decode(
            request.results,
            minimumConfidence: minimumKeypointConfidence,
            modelInputSize: modelInputSize,
            letterboxGeometry: geometry
        )
    }

    /// Decode the highest-confidence court instance's 10 keypoints from a YOLO-pose Core ML output.
    ///
    /// ultralytics YOLO-pose exports a single `MLMultiArray` shaped `[1, 5 + K*3, N]`
    /// (cx,cy,w,h,obj followed by x,y,conf for each keypoint and anchor), with coordinates in
    /// letterboxed model-input pixels (0...imgsz). The parity harness verifies this layout against
    /// the bundled export.
    static func decode(
        _ results: [VNObservation]?,
        minimumConfidence: Double,
        modelInputSize: Double,
        letterboxGeometry: CourtKeypointLetterboxGeometry? = nil
    ) -> CourtKeypointObservation? {
        guard let array = (results as? [VNCoreMLFeatureValueObservation])?
            .compactMap({ $0.featureValue.multiArrayValue })
            .first else { return nil }
        return decodeKeypoints(
            from: array,
            minimumConfidence: minimumConfidence,
            modelInputSize: modelInputSize,
            letterboxGeometry: letterboxGeometry
        )
    }

    /// Decode keypoints from the raw YOLO-pose tensor. Split out from `decode` so it is unit-testable
    /// against a synthetic `MLMultiArray` (a `VNCoreMLFeatureValueObservation` has no public init).
    static func decodeKeypoints(
        from array: MLMultiArray,
        minimumConfidence: Double,
        modelInputSize: Double,
        letterboxGeometry: CourtKeypointLetterboxGeometry? = nil
    ) -> CourtKeypointObservation? {
        let shape = array.shape.map(\.intValue)
        guard shape.count == 3 else { return nil }
        let channels = shape[1]
        let anchors = shape[2]
        let keypointCount = landmarkOrder.count
        // Expect EXACTLY 5 box/class channels followed by K*3 keypoint channels. An exact match
        // pins the frozen 10-landmark contract: a retrain that changed the keypoint count
        // shifts every channel offset, so fail safe here rather than silently mis-mapping.
        guard channels == 5 + keypointCount * 3, anchors > 0 else { return nil }

        let strideChannel = array.strides[1].intValue
        let strideAnchor = array.strides[2].intValue
        // Read the buffer in its ACTUAL precision. ultralytics CoreML pose exports are commonly
        // Float16; reinterpreting that as Float32 reads garbage and strides past a half-length
        // buffer (heap over-read). Fail safe (nil) for any unexpected dtype rather than corrupt.
        let value: (Int, Int) -> Double
        switch array.dataType {
        case .float32:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
            value = { Double(pointer[$0 * strideChannel + $1 * strideAnchor]) }
        case .float16:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
            value = { Double(pointer[$0 * strideChannel + $1 * strideAnchor]) }
        case .double:
            let pointer = array.dataPointer.assumingMemoryBound(to: Double.self)
            value = { pointer[$0 * strideChannel + $1 * strideAnchor] }
        default:
            return nil
        }

        // Pick the anchor with the highest objectness (channel index 4).
        var bestAnchor = -1
        var bestObjectness = 0.0
        for anchor in 0..<anchors {
            let objectness = value(4, anchor)
            if objectness > bestObjectness { bestObjectness = objectness; bestAnchor = anchor }
        }
        guard bestAnchor >= 0, bestObjectness >= minimumConfidence else { return nil }

        var keypoints: [CalibrationLandmark: CourtKeypoint] = [:]
        for (index, landmark) in landmarkOrder.enumerated() {
            let base = 5 + index * 3
            let confidence = value(base + 2, bestAnchor)
            guard confidence >= minimumConfidence else { continue }
            let rawX = value(base, bestAnchor)
            let rawY = value(base + 1, bestAnchor)
            let position: PlanarVector
            if let letterboxGeometry {
                // nil means the model placed this keypoint in the letterbox pad band — synthetic
                // gray with no image content — so drop it rather than invent an edge landmark.
                guard let unmapped = letterboxGeometry.sourceNormalizedPoint(modelX: rawX, modelY: rawY) else {
                    continue
                }
                position = unmapped
            } else {
                position = PlanarVector(
                    x: min(max(rawX / modelInputSize, 0), 1),
                    y: min(max(rawY / modelInputSize, 0), 1)
                )
            }
            keypoints[landmark] = CourtKeypoint(
                position: position,
                confidence: confidence
            )
        }
        return keypoints.isEmpty ? nil : CourtKeypointObservation(keypoints: keypoints)
    }

    /// The frame's pixels in display orientation, anchored at the origin. All downstream geometry
    /// (letterbox, decode, the normalized keypoint space) is computed in this oriented space.
    static func orientedImage(for frame: CameraFrame) -> CIImage {
        var image = CIImage(cvPixelBuffer: frame.pixelBuffer)
        guard frame.orientation != .up else { return image }
        image = image.oriented(frame.orientation)
        // `oriented` anchors the extent at the origin, but normalize defensively so the letterbox
        // transform math can always assume (0, 0).
        if image.extent.origin != .zero {
            image = image.transformed(by: CGAffineTransform(
                translationX: -image.extent.origin.x,
                y: -image.extent.origin.y
            ))
        }
        return image
    }

    private func makeLetterboxedPixelBuffer(
        from source: CIImage,
        geometry: CourtKeypointLetterboxGeometry
    ) -> CVPixelBuffer? {
        guard let pixelBufferPool else { return nil }
        var output: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pixelBufferPool, &output) == kCVReturnSuccess,
              let output else {
            return nil
        }

        let background = CIImage(color: CIColor(red: 114 / 255, green: 114 / 255, blue: 114 / 255))
            .cropped(to: CGRect(x: 0, y: 0, width: geometry.modelInputSize, height: geometry.modelInputSize))
        let image = source
            .transformed(by: CGAffineTransform(scaleX: geometry.scale, y: geometry.scale))
            .transformed(by: CGAffineTransform(translationX: geometry.paddingX, y: geometry.paddingY))
        let composited = image.composited(over: background)
        // Render into the source frame's own colorspace instead of forcing deviceRGB. The
        // camera delivers wide-gamut Display P3 buffers, and converting P3→sRGB here gamut-clips the
        // saturated red calibration lines the model keys on — and diverges from the
        // non-color-managed training decode. Rendering in the buffer's own space performs no gamut
        // conversion, keeping the red signal intact end to end.
        ciContext.render(
            composited,
            to: output,
            bounds: CGRect(x: 0, y: 0, width: geometry.modelInputSize, height: geometry.modelInputSize),
            colorSpace: source.colorSpace ?? CGColorSpaceCreateDeviceRGB()
        )
        return output
    }
}
