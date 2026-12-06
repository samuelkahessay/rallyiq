import XCTest
import AVFoundation
import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
@testable import RallyIQ

/// Exercises VisionCourtKeypointDetector.decodeKeypoints against synthetic YOLO-pose tensors. The
/// rest of the on-device path is dormant until a court keypoint model is bundled, but decode() will run UNCHANGED
/// once it ships — and ultralytics CoreML pose exports are commonly Float16, so reading the buffer
/// in the wrong precision would silently corrupt every coordinate. These tests pin that.
final class CourtKeypointDetectorTests: XCTestCase {
    private let modelInputSize: Double = 480
    private var order: [CalibrationLandmark] { VisionCourtKeypointDetector.landmarkOrder }

    /// A [1, 5 + K*3, 1] pose tensor with one high-objectness anchor whose keypoint i sits at pixel
    /// (100 + 10*i, 200 + 5*i) with confidence 0.9.
    private func makePoseTensor(
        dataType: MLMultiArrayDataType,
        pointForIndex: (Int) -> CGPoint = { CGPoint(x: 100 + 10 * $0, y: 200 + 5 * $0) }
    ) -> MLMultiArray {
        let k = order.count
        let channels = 5 + k * 3
        let array = try! MLMultiArray(shape: [1, NSNumber(value: channels), 1], dataType: dataType)
        for c in 0..<channels { array[[0, NSNumber(value: c), 0]] = 0 }
        array[[0, 4, 0]] = 0.9 // objectness
        for i in 0..<k {
            let base = 5 + i * 3
            let point = pointForIndex(i)
            array[[0, NSNumber(value: base), 0]] = NSNumber(value: Double(point.x))      // x (pixels)
            array[[0, NSNumber(value: base + 1), 0]] = NSNumber(value: Double(point.y))  // y (pixels)
            array[[0, NSNumber(value: base + 2), 0]] = 0.9                               // keypoint conf
        }
        return array
    }

    private func assertDecodesCorrectly(
        _ array: MLMultiArray, accuracy: Double,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let obs = VisionCourtKeypointDetector.decodeKeypoints(
            from: array, minimumConfidence: 0.30, modelInputSize: modelInputSize)
        guard let obs else { return XCTFail("decode returned nil", file: file, line: line) }
        XCTAssertEqual(obs.keypoints.count, order.count, file: file, line: line)
        for (i, landmark) in order.enumerated() {
            guard let kp = obs.keypoints[landmark] else {
                return XCTFail("missing \(landmark)", file: file, line: line)
            }
            XCTAssertEqual(kp.position.x, Double(100 + 10 * i) / modelInputSize, accuracy: accuracy, file: file, line: line)
            XCTAssertEqual(kp.position.y, Double(200 + 5 * i) / modelInputSize, accuracy: accuracy, file: file, line: line)
            XCTAssertEqual(kp.confidence, 0.9, accuracy: accuracy, file: file, line: line)
        }
    }

    func testDecodesFloat32PoseTensor() {
        assertDecodesCorrectly(makePoseTensor(dataType: .float32), accuracy: 1e-5)
    }

    func testDecodesFloat16PoseTensor() {
        // The bug this guards: a Float16 export read as Float32 yields garbage + a heap over-read.
        assertDecodesCorrectly(makePoseTensor(dataType: .float16), accuracy: 2e-3)
    }

    func testRejectsUnsupportedDataType() {
        // Int tensors are not a valid pose output; fail safe rather than reinterpret bytes.
        let array = makePoseTensor(dataType: .int32)
        XCTAssertNil(VisionCourtKeypointDetector.decodeKeypoints(
            from: array, minimumConfidence: 0.30, modelInputSize: modelInputSize))
    }

    func testRejectsWrongShape() {
        let array = try! MLMultiArray(shape: [1, 10], dataType: .float32)
        XCTAssertNil(VisionCourtKeypointDetector.decodeKeypoints(
            from: array, minimumConfidence: 0.30, modelInputSize: modelInputSize))
    }

    func testDropsKeypointsBelowConfidence() {
        let array = makePoseTensor(dataType: .float32)
        // t_point is index 4 in the frozen order; drop its confidence below threshold.
        let tPointConfChannel = 5 + 4 * 3 + 2
        array[[0, NSNumber(value: tPointConfChannel), 0]] = 0.1
        let obs = VisionCourtKeypointDetector.decodeKeypoints(
            from: array, minimumConfidence: 0.30, modelInputSize: modelInputSize)
        XCTAssertNil(obs?.keypoints[.tPoint])
        XCTAssertEqual(obs?.keypoints.count, order.count - 1)
    }

    func testDecodeUnmapsLetterboxedModelCoordinatesToSourceNormalizedFrame() {
        // A 1280x720 frame letterboxed into the 480x480 model input scales by 0.375 and pads
        // 105px on top/bottom. A model-space y of 105px is therefore source y=0, not 105/480.
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: CGSize(width: 1280, height: 720),
            modelInputSize: modelInputSize
        )
        let array = makePoseTensor(dataType: .float32) { _ in CGPoint(x: 0, y: 105) }

        let obs = VisionCourtKeypointDetector.decodeKeypoints(
            from: array,
            minimumConfidence: 0.30,
            modelInputSize: modelInputSize,
            letterboxGeometry: geometry
        )

        let keypoint = try? XCTUnwrap(obs?.keypoints[order[0]])
        XCTAssertEqual(keypoint?.position.x ?? .nan, 0, accuracy: 1e-6)
        XCTAssertEqual(keypoint?.position.y ?? .nan, 0, accuracy: 1e-6)
    }

    func testDropsKeypointDeepInLetterboxPadBand() {
        // A 1280x720 frame letterboxed into 480x480 has content only in model y 105...375; the
        // bands outside are synthetic gray with no image content. A keypoint the model places at
        // y=50 is a hallucination and must be DROPPED — clamping it would fabricate a confident
        // edge landmark and skew the homography.
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: CGSize(width: 1280, height: 720),
            modelInputSize: modelInputSize
        )
        let array = makePoseTensor(dataType: .float32) { i in
            i == 0 ? CGPoint(x: 240, y: 50) : CGPoint(x: 100 + 10 * i, y: 200 + 5 * i)
        }

        let obs = VisionCourtKeypointDetector.decodeKeypoints(
            from: array,
            minimumConfidence: 0.30,
            modelInputSize: modelInputSize,
            letterboxGeometry: geometry
        )

        XCTAssertNil(obs?.keypoints[order[0]], "pad-band keypoint must be absent, not clamped")
        XCTAssertEqual(obs?.keypoints.count, order.count - 1)
    }

    func testClampsKeypointWithinToleranceOfContentEdge() throws {
        // Content starts at model y=105; y=104 is 1 model pixel outside — inside the ~2px
        // quantization tolerance — so the keypoint is kept and clamped to the content edge.
        let geometry = CourtKeypointLetterboxGeometry(
            sourceSize: CGSize(width: 1280, height: 720),
            modelInputSize: modelInputSize
        )
        let array = makePoseTensor(dataType: .float32) { i in
            i == 0 ? CGPoint(x: 240, y: 104) : CGPoint(x: 100 + 10 * i, y: 200 + 5 * i)
        }

        let obs = VisionCourtKeypointDetector.decodeKeypoints(
            from: array,
            minimumConfidence: 0.30,
            modelInputSize: modelInputSize,
            letterboxGeometry: geometry
        )

        XCTAssertEqual(obs?.keypoints.count, order.count)
        let keypoint = try XCTUnwrap(obs?.keypoints[order[0]])
        XCTAssertEqual(keypoint.position.x, 0.5, accuracy: 1e-6) // (240 / 0.375) / 1280
        XCTAssertEqual(keypoint.position.y, 0, accuracy: 1e-6)
    }

    // MARK: - Model contract validation

    func testValidatedSquareInputSizeAcceptsSquareRejectsRest() {
        // The input side is read from the model, not the hardcoded 480 — a re-export at
        // another square imgsz is honored, but a non-square / degenerate input is rejected so the
        // detector degrades to manual instead of mis-scaling every keypoint.
        XCTAssertEqual(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 480, pixelsHigh: 480), 480)
        XCTAssertEqual(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 640, pixelsHigh: 640), 640)
        XCTAssertNil(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 480, pixelsHigh: 640))
        XCTAssertNil(VisionCourtKeypointDetector.validatedSquareInputSize(pixelsWide: 0, pixelsHigh: 0))
    }

    func testPoseMetadataCompatibilityMatchesFrozenContract() {
        XCTAssertTrue(VisionCourtKeypointDetector.isPoseMetadataCompatible(
            kptShape: "[10, 3]", names: "{0: 'court'}"))
        // Absent metadata can't be asserted here, so it stays compatible — the exact channel-count
        // check and the pinned order fingerprint remain the primary guards.
        XCTAssertTrue(VisionCourtKeypointDetector.isPoseMetadataCompatible(kptShape: nil, names: nil))
    }

    func testPoseMetadataCompatibilityRejectsChangedContract() {
        // A retrain that changed the keypoint count, dims, or class must degrade to manual.
        XCTAssertFalse(VisionCourtKeypointDetector.isPoseMetadataCompatible(
            kptShape: "[12, 3]", names: "{0: 'court'}"))
        XCTAssertFalse(VisionCourtKeypointDetector.isPoseMetadataCompatible(
            kptShape: "[10, 2]", names: "{0: 'court'}"))
        XCTAssertFalse(VisionCourtKeypointDetector.isPoseMetadataCompatible(
            kptShape: "[10, 3]", names: "{0: 'player'}"))
        XCTAssertFalse(VisionCourtKeypointDetector.isPoseMetadataCompatible(
            kptShape: "[10, 3]", names: "{0: 'court', 1: 'net'}"))
    }

    func testLandmarkOrderFingerprintPinsFrozenOrder() {
        // Byte-matches training/court/court_keypoints.yaml. A reorder silently remaps
        // keypoints under the wrong labels, so this fingerprint must only change deliberately.
        XCTAssertEqual(
            VisionCourtKeypointDetector.landmarkOrderFingerprint,
            "front_left,front_right,short_left_wall,short_left_outer,t_point,"
            + "short_right_outer,short_right_wall,service_left_rear,service_center_rear,service_right_rear"
        )
    }

    func testDecodeRejectsWrongChannelCount() {
        // Exactly 5 + K*3 channels are the frozen layout; an extra channel means a retrain shifted
        // every offset, so decode must fail safe rather than mis-map.
        let k = order.count
        let channels = 5 + k * 3 + 1
        let array = try! MLMultiArray(shape: [1, NSNumber(value: channels), 1], dataType: .float32)
        for c in 0..<channels { array[[0, NSNumber(value: c), 0]] = 0 }
        array[[0, 4, 0]] = 0.9
        XCTAssertNil(VisionCourtKeypointDetector.decodeKeypoints(
            from: array, minimumConfidence: 0.30, modelInputSize: modelInputSize))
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
