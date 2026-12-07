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

/// The court model was trained on square letterboxed inputs, not stretched frames. This helper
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

/// Core ML keypoint detector for the court, implementing the `heatmap-v1` model contract: one
/// square `image` input and one `heatmaps` output of shape `[1, 10, S, S]`, one probability map per
/// landmark in `landmarkOrder`. The compiled model is loaded by a stable resource name. If it is
/// absent from the bundle, or its metadata does not match the contract, `detect` returns nil so
/// calibration degrades gracefully to the manual tap flow rather than crashing.
///
/// `VNCoreMLModel` is immutable and safe for concurrent inference, so the model is loaded once and
/// a fresh `VNCoreMLRequest` is created per call — no mutable request state is shared, keeping the
/// detector safe to call from a calibration actor under Swift 6 strict concurrency.
final class VisionCourtKeypointDetector: CourtKeypointDetecting, @unchecked Sendable {
    private let model: VNCoreMLModel?
    private let minimumKeypointConfidence: Double
    /// Side length the model actually declares as its square image input — read from the loaded
    /// model at init, not trusted from a hardcoded default — and used to normalize the raw
    /// heatmap coordinates back to the source frame after letterbox inversion.
    private let modelInputSize: Double
    private let ciContext: CIContext
    private let pixelBufferPool: CVPixelBufferPool?

    /// Resource name of the compiled court model in the app bundle.
    static let bundledModelName = "CourtKeypointModel"

    init(
        modelName: String = bundledModelName,
        minimumKeypointConfidence: Double = 0.30,
        expectedModelInputSize: Double = 480  // fallback only when no model is bundled (v1 = 480)
    ) {
        self.minimumKeypointConfidence = minimumKeypointConfidence
        // No colour management: the model was trained on the raw bytes of non-colour-managed
        // decodes, so the frame's bytes must reach it unconverted whatever colour tags the camera
        // attaches (Rec. 709 or Display P3), and the pad must be exactly the training grey.
        self.ciContext = CIContext(options: [.workingColorSpace: NSNull()])
        // Read the model's real input side and contract metadata at load rather than trusting a
        // hardcoded 480: a re-export at another size would silently mis-scale every keypoint, and
        // a model with another landmark order would silently mis-map them. On any mismatch we
        // drop the model so calibration degrades to the manual tap flow instead of emitting garbage.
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

    /// The frozen court-keypoint channel order of the `heatmaps` output. A reorder silently maps,
    /// e.g., `tPoint → frontRight`. This is the geometric order, which is deliberately *not*
    /// `CalibrationLandmark.allCases` order (that one is alphabetical).
    static let landmarkOrder: [CalibrationLandmark] = [
        .frontLeft, .frontRight, .shortLeftWall, .shortLeftOuter, .tPoint,
        .shortRightOuter, .shortRightWall, .serviceLeftRear, .serviceCenterRear, .serviceRightRear,
    ]

    /// Stable fingerprint of the frozen channel order above. Pinned by a unit test so an accidental
    /// reorder fails CI instead of shipping, and written into the model's metadata at export so the
    /// app can refuse a model trained with another order.
    static var landmarkOrderFingerprint: String {
        landmarkOrder.map(\.rawValue).joined(separator: ",")
    }

    // MARK: - Model contract validation

    /// Loads the compiled model and enforces its input size and metadata contract before use. Returns the
    /// Vision model and its real square input side, or nil when the model is absent or violates the
    /// contract — the caller then degrades to the manual tap flow. `ModelAvailability` uses the same
    /// check, so the UI never offers automatic Court Lock that the detector would refuse.
    static func loadValidatedModel(
        named name: String,
        bundle: Bundle = .main
    ) -> (model: VNCoreMLModel, inputSize: Double)? {
        guard let url = bundle.url(forResource: name, withExtension: "mlmodelc"),
              let core = try? MLModel(contentsOf: url, configuration: modelConfiguration) else { return nil }
        let description = core.modelDescription
        guard let inputSize = validatedInputSize(from: description),
              isContractCompatible(metadata: description.metadata) else {
            return nil
        }
        guard let vision = try? VNCoreMLModel(for: core) else { return nil }
        return (vision, inputSize)
    }

    /// The iOS Simulator runs Core ML's GPU path through the host's Metal, and for this float16
    /// model it returns all-zero heatmaps, so the simulator never found a keypoint and never locked.
    /// Its CPU path returns the exported model's heatmaps. A device uses every compute unit.
    private static var modelConfiguration: MLModelConfiguration {
        let configuration = MLModelConfiguration()
        #if targetEnvironment(simulator)
        configuration.computeUnits = .cpuOnly
        #endif
        return configuration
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

    /// Model contract identifier carried in the model's creator-defined metadata.
    static let contractIdentifier = "heatmap-v1"
    static let contractMetadataKey = "rallyiq.court.contract"
    static let landmarksMetadataKey = "rallyiq.court.landmarks"

    /// Reads the contract keys from the model's creator-defined metadata and checks them.
    static func isContractCompatible(metadata: [MLModelMetadataKey: Any]) -> Bool {
        let creatorDefined = metadata[.creatorDefinedKey] as? [String: String]
        return isContractCompatible(
            contract: creatorDefined?[contractMetadataKey],
            landmarks: creatorDefined?[landmarksMetadataKey]
        )
    }

    /// True only when the contract id and the landmark order both match exactly. Absent metadata
    /// rejects the model: every export is ours, so a model without the keys is not one we trained.
    static func isContractCompatible(contract: String?, landmarks: String?) -> Bool {
        contract == contractIdentifier && landmarks == landmarkOrderFingerprint
    }

    func detect(in frame: CameraFrame) async throws -> CourtKeypointObservation? {
        guard let model, let input = modelInput(for: frame) else { return nil }

        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = .scaleFill

        // The input buffer is already display-oriented and letterboxed, so the handler sees .up.
        let handler = VNImageRequestHandler(cvPixelBuffer: input.pixelBuffer, orientation: .up)
        try handler.perform([request])

        return Self.decode(
            request.results,
            minimumConfidence: minimumKeypointConfidence,
            modelInputSize: modelInputSize,
            letterboxGeometry: input.geometry
        )
    }

    /// The letterboxed square image the model reads for `frame`, and the geometry that maps model
    /// pixels back to the frame. Letterbox geometry and the reported normalized space are both
    /// computed from the ORIENTED extent: `CourtCalibrator` de-normalizes against a
    /// display-oriented `sourceSize`, so a .right frame must be measured with its dimensions
    /// swapped, not from the raw buffer.
    func modelInput(for frame: CameraFrame) -> (pixelBuffer: CVPixelBuffer, geometry: CourtKeypointLetterboxGeometry)? {
        let orientedImage = Self.orientedImage(for: frame)
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: orientedImage.extent.size,
            modelInputSize: modelInputSize
        )
        guard let pixelBuffer = makeLetterboxedPixelBuffer(from: orientedImage, geometry: geometry) else {
            return nil
        }
        return (pixelBuffer, geometry)
    }

    /// Decodes the `heatmaps` output of a Vision request into court keypoints.
    static func decode(
        _ results: [VNObservation]?,
        minimumConfidence: Double,
        modelInputSize: Double,
        letterboxGeometry: CourtKeypointLetterboxGeometry? = nil
    ) -> CourtKeypointObservation? {
        guard let array = (results as? [VNCoreMLFeatureValueObservation])?
            .first(where: { $0.featureName == "heatmaps" })?
            .featureValue.multiArrayValue else { return nil }
        return decodeHeatmaps(
            from: array,
            minimumConfidence: minimumConfidence,
            modelInputSize: modelInputSize,
            letterboxGeometry: letterboxGeometry
        )
    }

    /// Decodes a `[1, 10, S, S]` (or `[10, S, S]`) probability heatmap tensor, one channel per
    /// landmark in `landmarkOrder`. Per channel the peak cell gives the confidence; a log-parabola
    /// fit through the peak and its two neighbours on each axis refines it to sub-cell precision.
    /// Split out from `decode` so it is unit-testable against a synthetic `MLMultiArray` (a
    /// `VNCoreMLFeatureValueObservation` has no public init).
    static func decodeHeatmaps(
        from array: MLMultiArray,
        minimumConfidence: Double,
        modelInputSize: Double,
        letterboxGeometry: CourtKeypointLetterboxGeometry? = nil
    ) -> CourtKeypointObservation? {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count == 3 || (shape.count == 4 && shape[0] == 1) else { return nil }
        let offset = shape.count - 3
        let channels = shape[offset]
        let height = shape[offset + 1]
        let width = shape[offset + 2]
        let inputSide = Int(modelInputSize)
        guard channels == landmarkOrder.count, height == width, height > 0,
              inputSide % height == 0 else { return nil }
        let cells = height
        let cellStride = Double(inputSide / cells)
        let channelStride = strides[offset]
        let rowStride = strides[offset + 1]
        let colStride = strides[offset + 2]

        // Read the buffer in its ACTUAL precision: reinterpreting Float16 as Float32 reads garbage
        // and strides past a half-length buffer. Fail safe (nil) for any other dtype.
        let value: (Int, Int, Int) -> Double
        switch array.dataType {
        case .float32:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
            value = { Double(pointer[$0 * channelStride + $1 * rowStride + $2 * colStride]) }
        case .float16:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
            value = { Double(pointer[$0 * channelStride + $1 * rowStride + $2 * colStride]) }
        case .double:
            let pointer = array.dataPointer.assumingMemoryBound(to: Double.self)
            value = { pointer[$0 * channelStride + $1 * rowStride + $2 * colStride] }
        default:
            return nil
        }

        /// Offset in cells of the true peak from the centre cell, from a parabola fitted to the
        /// log of three samples. Flat or convex neighbourhoods give no shift.
        func refine(_ left: Double, _ centre: Double, _ right: Double) -> Double {
            let l = log(max(left, 1e-6)), c = log(max(centre, 1e-6)), r = log(max(right, 1e-6))
            let curvature = l - 2 * c + r
            guard curvature < -1e-9 else { return 0 }
            return min(max(0.5 * (l - r) / curvature, -1), 1)
        }

        var keypoints: [CalibrationLandmark: CourtKeypoint] = [:]
        for (channel, landmark) in landmarkOrder.enumerated() {
            var peak = -Double.infinity
            var peakRow = 0
            var peakCol = 0
            for row in 0..<cells {
                for col in 0..<cells {
                    let candidate = value(channel, row, col)
                    if candidate > peak { peak = candidate; peakRow = row; peakCol = col }
                }
            }
            guard peak >= minimumConfidence else { continue }
            var u = Double(peakCol)
            var v = Double(peakRow)
            if peakCol > 0, peakCol < cells - 1 {
                u += refine(value(channel, peakRow, peakCol - 1), peak, value(channel, peakRow, peakCol + 1))
            }
            if peakRow > 0, peakRow < cells - 1 {
                v += refine(value(channel, peakRow - 1, peakCol), peak, value(channel, peakRow + 1, peakCol))
            }
            let modelX = (u + 0.5) * cellStride
            let modelY = (v + 0.5) * cellStride
            let position: PlanarVector
            if let letterboxGeometry {
                // nil means the model placed this keypoint in the letterbox pad band — synthetic
                // gray with no image content — so drop it rather than invent an edge landmark.
                guard let unmapped = letterboxGeometry.sourceNormalizedPoint(modelX: modelX, modelY: modelY) else {
                    continue
                }
                position = unmapped
            } else {
                position = PlanarVector(
                    x: min(max(modelX / modelInputSize, 0), 1),
                    y: min(max(modelY / modelInputSize, 0), 1)
                )
            }
            keypoints[landmark] = CourtKeypoint(position: position, confidence: peak)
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
        // A 1080p frame shrinks about 4x. A plain affine scale samples between source pixels and
        // drops court lines thinner than a model pixel; Lanczos averages them in, as the training
        // resize (`letterbox_bytes`) does.
        let image = source
            .applyingFilter("CILanczosScaleTransform", parameters: [
                kCIInputScaleKey: geometry.scale,
                kCIInputAspectRatioKey: 1,
            ])
            .transformed(by: CGAffineTransform(translationX: geometry.paddingX, y: geometry.paddingY))
        let composited = image.composited(over: background)
        ciContext.render(
            composited,
            to: output,
            bounds: CGRect(x: 0, y: 0, width: geometry.modelInputSize, height: geometry.modelInputSize),
            colorSpace: nil
        )
        return output
    }
}
