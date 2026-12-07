import XCTest
import AVFoundation
import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Vision
@testable import RallyIQ

/// Exercises the `heatmap-v1` decode and metadata contract of VisionCourtKeypointDetector against
/// synthetic heatmap tensors, so the on-device path is pinned without a bundled model.
final class CourtKeypointDetectorTests: XCTestCase {
    private var order: [CalibrationLandmark] { VisionCourtKeypointDetector.landmarkOrder }

    /// One non-zero heatmap cell: channel, row, column, probability.
    private typealias Cell = (channel: Int, row: Int, col: Int, value: Double)

    /// A zeroed heatmap tensor with the given cells set.
    private func makeHeatmaps(
        shape: [Int] = [1, 10, 8, 8],
        dataType: MLMultiArrayDataType = .float32,
        cells: [Cell]
    ) -> MLMultiArray {
        let array = try! MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: dataType)
        for index in 0..<array.count { array[index] = 0 }
        let leading = Array(repeating: NSNumber(value: 0), count: shape.count - 3)
        for cell in cells {
            let key = leading + [NSNumber(value: cell.channel), NSNumber(value: cell.row), NSNumber(value: cell.col)]
            array[key] = NSNumber(value: cell.value)
        }
        return array
    }

    /// The three reference vectors, on channels 0, 1 and 2 (stride 4, S = 8, input side 32).
    private var referenceCells: [Cell] {
        [
            (0, 3, 4, 0.8), (0, 3, 3, 0.2), (0, 3, 5, 0.5), (0, 2, 4, 0.4), (0, 4, 4, 0.1),
            (1, 0, 7, 0.9), (1, 0, 6, 0.3), (1, 1, 7, 0.6),
            (2, 5, 2, 0.6), (2, 5, 1, 0.3), (2, 5, 3, 0.3), (2, 4, 2, 0.05), (2, 6, 2, 0.0),
        ]
    }

    private func decodeSmall(
        _ array: MLMultiArray, minimumConfidence: Double = 0.30, modelInputSize: Double = 32
    ) -> CourtKeypointObservation? {
        VisionCourtKeypointDetector.decodeHeatmaps(
            from: array, minimumConfidence: minimumConfidence, modelInputSize: modelInputSize)
    }

    private func assertReferenceVectors(
        _ obs: CourtKeypointObservation?, pixelAccuracy: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        guard let obs else { return XCTFail("decode returned nil", file: file, line: line) }
        XCTAssertEqual(obs.keypoints.count, 3, file: file, line: line)
        let expected: [(Int, Double, Double, Double)] = [
            (0, 18.9872, 13.0, 0.8), (1, 30.0, 2.0, 0.9), (2, 10.0, 20.6295, 0.6),
        ]
        for (channel, x, y, confidence) in expected {
            guard let keypoint = obs.keypoints[order[channel]] else {
                return XCTFail("missing channel \(channel)", file: file, line: line)
            }
            XCTAssertEqual(keypoint.position.x * 32, x, accuracy: pixelAccuracy, file: file, line: line)
            XCTAssertEqual(keypoint.position.y * 32, y, accuracy: pixelAccuracy, file: file, line: line)
            XCTAssertEqual(keypoint.confidence, confidence, accuracy: 1e-3, file: file, line: line)
        }
    }

    func testDecodesReferenceVectorsFromFloat32() {
        assertReferenceVectors(decodeSmall(makeHeatmaps(cells: referenceCells)), pixelAccuracy: 1e-3)
    }

    func testDecodesReferenceVectorsFromFloat16() {
        // A Float16 export read as Float32 would yield garbage and a heap over-read.
        let array = makeHeatmaps(dataType: .float16, cells: referenceCells)
        assertReferenceVectors(decodeSmall(array), pixelAccuracy: 0.05)
    }

    func testDecodesThreeDimensionalHeatmaps() {
        let array = makeHeatmaps(shape: [10, 8, 8], cells: referenceCells)
        assertReferenceVectors(decodeSmall(array), pixelAccuracy: 1e-3)
    }

    func testRejectsUnsupportedDataType() {
        let array = makeHeatmaps(dataType: .int32, cells: referenceCells)
        XCTAssertNil(decodeSmall(array))
    }

    func testRejectsWrongChannelCount() {
        XCTAssertNil(decodeSmall(makeHeatmaps(shape: [1, 9, 8, 8], cells: [(0, 3, 4, 0.8)])))
        XCTAssertNil(decodeSmall(makeHeatmaps(shape: [1, 11, 8, 8], cells: [(0, 3, 4, 0.8)])))
    }

    func testRejectsNonSquareMap() {
        XCTAssertNil(decodeSmall(makeHeatmaps(shape: [1, 10, 8, 6], cells: [(0, 3, 4, 0.8)])))
    }

    func testRejectsMapSizeThatDoesNotDivideInput() {
        XCTAssertNil(decodeSmall(makeHeatmaps(shape: [1, 10, 7, 7], cells: [(0, 3, 4, 0.8)])))
    }

    func testRejectsWrongRank() {
        let array = try! MLMultiArray(shape: [1, 10], dataType: .float32)
        XCTAssertNil(decodeSmall(array))
    }

    func testDropsLandmarksBelowConfidence() {
        let array = makeHeatmaps(cells: [(0, 3, 4, 0.8), (1, 0, 7, 0.1)])
        let obs = decodeSmall(array)
        XCTAssertEqual(obs?.keypoints.count, 1)
        XCTAssertNotNil(obs?.keypoints[order[0]])
        XCTAssertNil(obs?.keypoints[order[1]])
    }

    func testReturnsNilWhenNoLandmarkSurvives() {
        XCTAssertNil(decodeSmall(makeHeatmaps(cells: [(0, 3, 4, 0.1)])))
    }

    func testDecodeUnmapsLetterboxedPeakToSourceNormalizedPoint() throws {
        // A 1920x1080 frame letterboxed into 480x480 scales by 0.25 and pads 105px top and bottom.
        // Cell (row 76, col 30) of a stride-4 map is centred at model (122, 306), which is source
        // (488, 804) px, i.e. normalized (488/1920, 804/1080).
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: CGSize(width: 1920, height: 1080), modelInputSize: 480)
        let array = makeHeatmaps(shape: [1, 10, 120, 120], cells: [(3, 76, 30, 0.9)])
        let obs = VisionCourtKeypointDetector.decodeHeatmaps(
            from: array, minimumConfidence: 0.30, modelInputSize: 480, letterboxGeometry: geometry)
        let keypoint = try XCTUnwrap(obs?.keypoints[order[3]])
        XCTAssertEqual(keypoint.position.x, 488.0 / 1920.0, accuracy: 1e-6)
        XCTAssertEqual(keypoint.position.y, 804.0 / 1080.0, accuracy: 1e-6)
    }

    func testDropsPeakInLetterboxPadBand() {
        // Model y = 50 is inside the synthetic gray band above the content (which starts at 105),
        // so the landmark is a hallucination and must be dropped, not clamped to the edge.
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: CGSize(width: 1920, height: 1080), modelInputSize: 480)
        let array = makeHeatmaps(
            shape: [1, 10, 120, 120], cells: [(0, 12, 60, 0.9), (1, 76, 30, 0.9)])
        let obs = VisionCourtKeypointDetector.decodeHeatmaps(
            from: array, minimumConfidence: 0.30, modelInputSize: 480, letterboxGeometry: geometry)
        XCTAssertNil(obs?.keypoints[order[0]], "pad-band landmark must be absent, not clamped")
        XCTAssertNotNil(obs?.keypoints[order[1]])
    }

    // MARK: - Model contract validation

    func testValidatedSquareInputSizeAcceptsSquareRejectsRest() {
        // The input side is read from the model, not the hardcoded 480, so a re-export at
        // another square size is honored but a non-square or degenerate input is rejected.
        XCTAssertEqual(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 480, pixelsHigh: 480), 480)
        XCTAssertEqual(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 640, pixelsHigh: 640), 640)
        XCTAssertNil(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 480, pixelsHigh: 640))
        XCTAssertNil(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 0, pixelsHigh: 0))
    }

    func testMetadataAcceptsMatchingContract() {
        XCTAssertTrue(VisionCourtKeypointDetector.isContractCompatible(
            contract: "heatmap-v1", landmarks: VisionCourtKeypointDetector.landmarkOrderFingerprint))
    }

    func testMetadataRejectsAbsentKeys() {
        XCTAssertFalse(VisionCourtKeypointDetector.isContractCompatible(contract: nil, landmarks: nil))
        XCTAssertFalse(VisionCourtKeypointDetector.isContractCompatible(
            contract: "heatmap-v1", landmarks: nil))
        XCTAssertFalse(VisionCourtKeypointDetector.isContractCompatible(
            contract: nil, landmarks: VisionCourtKeypointDetector.landmarkOrderFingerprint))
    }

    func testMetadataRejectsWrongContract() {
        XCTAssertFalse(VisionCourtKeypointDetector.isContractCompatible(
            contract: "heatmap-v2", landmarks: VisionCourtKeypointDetector.landmarkOrderFingerprint))
    }

    func testMetadataRejectsWrongLandmarkOrder() {
        let reordered = VisionCourtKeypointDetector.landmarkOrder.reversed()
            .map(\.rawValue).joined(separator: ",")
        XCTAssertFalse(VisionCourtKeypointDetector.isContractCompatible(
            contract: "heatmap-v1", landmarks: reordered))
    }

    func testMetadataReadsCreatorDefinedDictionary() {
        let good: [MLModelMetadataKey: Any] = [.creatorDefinedKey: [
            "rallyiq.court.contract": "heatmap-v1",
            "rallyiq.court.landmarks": VisionCourtKeypointDetector.landmarkOrderFingerprint,
        ]]
        XCTAssertTrue(VisionCourtKeypointDetector.isContractCompatible(metadata: good))
        XCTAssertFalse(VisionCourtKeypointDetector.isContractCompatible(metadata: [:]))
    }

    func testLandmarkOrderFingerprintPinsFrozenOrder() {
        // A reorder silently remaps
        // keypoints under the wrong labels, so this fingerprint must only change deliberately.
        XCTAssertEqual(
            VisionCourtKeypointDetector.landmarkOrderFingerprint,
            "front_left,front_right,short_left_wall,short_left_outer,t_point,"
            + "short_right_outer,short_right_wall,service_left_rear,service_center_rear,service_right_rear"
        )
    }

    func testOrientedImageSwapsDimensionsForRightOrientedFrame() throws {
        // detect() computes the letterbox geometry and the normalized keypoint space from this
        // oriented extent, matching the display-oriented sourceSize CourtCalibrator
        // de-normalizes against — a .right frame must be measured with swapped dimensions.
        let pixelBuffer = try Self.makeSolidPixelBuffer(width: 64, height: 32, gray: 114)

        let rightFrame = CameraFrame(pixelBuffer: pixelBuffer, time: 0, orientation: .right)
        XCTAssertEqual(
            VisionCourtKeypointDetector.orientedImage(for: rightFrame).extent,
            CGRect(x: 0, y: 0, width: 32, height: 64)
        )

        let upFrame = CameraFrame(pixelBuffer: pixelBuffer, time: 0, orientation: .up)
        XCTAssertEqual(
            VisionCourtKeypointDetector.orientedImage(for: upFrame).extent,
            CGRect(x: 0, y: 0, width: 64, height: 32)
        )
    }

    func testMissingModelReturnsNilGracefully() async throws {
        let detector = VisionCourtKeypointDetector(modelName: "DefinitelyMissingCourtModel")
        XCTAssertFalse(detector.isAvailable)

        let pixelBuffer = try Self.makeSolidPixelBuffer(width: 1280, height: 720, gray: 114)
        let observation = try await detector.detect(
            in: CameraFrame(pixelBuffer: pixelBuffer, time: 0, orientation: .up)
        )

        XCTAssertNil(observation)
    }

    // MARK: - Model input

    /// The pad must be the grey the model was trained on (`PAD_VALUE` = 114) and the picture's bytes
    /// must reach the model unchanged, whatever colour tags the camera puts on its buffers.
    func testModelInputKeepsTrainingGreyPadAndFrameBytesUnderCameraColourTags() throws {
        let detector = VisionCourtKeypointDetector()
        for primaries in [kCVImageBufferColorPrimaries_ITU_R_709_2, kCVImageBufferColorPrimaries_P3_D65] {
            let frame = try Self.makeTaggedFrame(primaries: primaries) { _, _ in (blue: 40, green: 40, red: 200) }
            let input = try XCTUnwrap(detector.modelInput(for: frame))
            let pad = Self.pixel(input.pixelBuffer, x: 240, y: 10)
            let picture = Self.pixel(input.pixelBuffer, x: 240, y: 240)
            XCTAssertEqual(pad.red, 114, accuracy: 1, "pad under \(primaries)")
            XCTAssertEqual(pad.green, 114, accuracy: 1, "pad under \(primaries)")
            XCTAssertEqual(pad.blue, 114, accuracy: 1, "pad under \(primaries)")
            XCTAssertEqual(picture.red, 200, accuracy: 1, "picture under \(primaries)")
            XCTAssertEqual(picture.green, 40, accuracy: 1, "picture under \(primaries)")
            XCTAssertEqual(picture.blue, 40, accuracy: 1, "picture under \(primaries)")
        }
    }

    /// A 1080p frame shrinks 4x into the model, so a court line two source pixels wide is half a
    /// model pixel wide. The shrink must average it in, as the training resize does, rather than
    /// sample between it and lose it.
    func testModelInputKeepsACourtLineThinnerThanAModelPixel() throws {
        let frame = try Self.makeTaggedFrame(primaries: kCVImageBufferColorPrimaries_ITU_R_709_2) { x, _ in
            (963...964).contains(x) ? (blue: 255, green: 255, red: 255) : (blue: 0, green: 0, red: 0)
        }
        let input = try XCTUnwrap(VisionCourtKeypointDetector().modelInput(for: frame))
        let brightest = (236...244).map { Self.pixel(input.pixelBuffer, x: $0, y: 240).red }.max() ?? 0
        XCTAssertGreaterThan(brightest, 40, "the line vanished from the model input")
    }

    /// The bundled model must produce heatmaps in the runtime the tests run in. The simulator's
    /// Core ML GPU path returned all zeros for it, so automatic Court Lock never locked there.
    func testBundledModelProducesHeatmaps() throws {
        guard let loaded = VisionCourtKeypointDetector.loadValidatedModel(
            named: VisionCourtKeypointDetector.bundledModelName
        ) else {
            throw XCTSkip("No court model in the app bundle; run scripts/fetch-court-model.")
        }
        // A red short line and half-court line meeting at a T on a grey floor.
        let frame = try Self.makeTaggedFrame(primaries: kCVImageBufferColorPrimaries_ITU_R_709_2) { x, y in
            (abs(y - 700) < 6 || (abs(x - 960) < 6 && y > 700)) ? (blue: 40, green: 40, red: 200) : (blue: 150, green: 160, red: 170)
        }
        let input = try XCTUnwrap(VisionCourtKeypointDetector().modelInput(for: frame))
        let request = VNCoreMLRequest(model: loaded.model)
        request.imageCropAndScaleOption = .scaleFill
        try VNImageRequestHandler(cvPixelBuffer: input.pixelBuffer, orientation: .up).perform([request])
        let heatmaps = try XCTUnwrap((request.results as? [VNCoreMLFeatureValueObservation])?
            .first { $0.featureName == "heatmaps" }?.featureValue.multiArrayValue)
        let shape = heatmaps.shape.map(\.intValue)
        var peak = 0.0
        for channel in 0..<shape[1] {
            for row in 0..<shape[2] {
                for col in 0..<shape[3] {
                    peak = max(peak, heatmaps[[0, channel, row, col].map { NSNumber(value: $0) }].doubleValue)
                }
            }
        }
        XCTAssertGreaterThan(peak, 0.01, "the court model returned empty heatmaps")
    }

    /// A 1920x1080 32BGRA frame with the colour tags AVCapture attaches.
    private static func makeTaggedFrame(
        primaries: CFString,
        pixel: (Int, Int) -> (blue: UInt8, green: UInt8, red: UInt8)
    ) throws -> CameraFrame {
        let width = 1920, height = 1080
        var created: CVPixelBuffer?
        let attributes: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        let status = CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attributes as CFDictionary, &created)
        guard status == kCVReturnSuccess, let buffer = created else {
            throw NSError(domain: "CourtKeypointDetectorTests", code: Int(status))
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        let base = CVPixelBufferGetBaseAddress(buffer)!
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let value = pixel(x, y)
                row[x * 4] = value.blue
                row[x * 4 + 1] = value.green
                row[x * 4 + 2] = value.red
                row[x * 4 + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, primaries, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        return CameraFrame(pixelBuffer: buffer, time: 0, orientation: .up)
    }

    /// One BGRA pixel of a buffer, as integers.
    private static func pixel(_ buffer: CVPixelBuffer, x: Int, y: Int) -> (red: Double, green: Double, blue: Double) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let row = CVPixelBufferGetBaseAddress(buffer)!
            .advanced(by: y * CVPixelBufferGetBytesPerRow(buffer))
            .assumingMemoryBound(to: UInt8.self)
        return (Double(row[x * 4 + 2]), Double(row[x * 4 + 1]), Double(row[x * 4]))
    }

    private static func makeSolidPixelBuffer(width: Int, height: Int, gray: UInt8) throws -> CVPixelBuffer {
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            nil,
            &pixelBuffer
        )
        guard status == kCVReturnSuccess, let pixelBuffer else {
            throw NSError(domain: "CourtKeypointDetectorTests", code: Int(status))
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return pixelBuffer }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        for y in 0..<height {
            let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                row[x * 4] = gray
                row[x * 4 + 1] = gray
                row[x * 4 + 2] = gray
                row[x * 4 + 3] = 255
            }
        }
        return pixelBuffer
    }
}
