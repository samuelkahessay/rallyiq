import XCTest
import CoreGraphics
import CoreVideo
import ImageIO
import simd
@testable import RallyIQ

/// Replays recorded court frames through the app's own automatic Court Lock pipeline: the bundled
/// model behind `VisionCourtKeypointDetector`, `CourtCalibrator` with its default configuration, and
/// `CourtAutoCalibrationFeed` built and called the way `LiveVisionEngine` builds and calls it.
///
/// Skipped unless `RALLYIQ_COURT_CLIPS` names a directory of clips. Each clip is a directory of
/// time-ordered JPEG frames from one fixed camera plus a `cal.json` whose `landmarks_px` are
/// hand-measured landmark pixels. Pass the variable through xcodebuild with the runner prefix:
///
///     TEST_RUNNER_RALLYIQ_COURT_CLIPS=<dir> xcodebuild test ... \
///       -only-testing:RallyIQTests/CourtLockReplayTests
///
/// `RALLYIQ_COURT_COLOR` picks the colour tags put on each frame (`709`, the default, `srgb`,
/// `p3`, or `none`) so colour handling can be compared. The test prints one report line per clip
/// and writes the report, plus the detector's raw keypoints on a few frames per clip for
/// `training/court/compare_swift_parity.py`, to a JSON file whose path it prints. The file goes in
/// `RALLYIQ_COURT_REPLAY_OUT` when set, else the test's temporary directory, which the simulator
/// clears on the next install.
final class CourtLockReplayTests: XCTestCase {
    /// Frames fed before a clip counts as never locking: five passes over a 30-frame clip.
    private let frameBudget = 150
    /// Loose regression guard on a locked court's worst floor error, in metres: twice the worst
    /// probe error of the Python reference on the held-out clips (24.7 cm). A Swift-side bug
    /// such as a flipped axis or a mis-scaled letterbox misplaces the court by metres, not by this.
    private let worstFloorErrorBoundM = 0.50
    /// Frames per clip whose raw keypoints are written out for the Swift/Python parity check.
    private let parityFrameIndices = [0, 10, 20]

    func testCourtLockReplayOnRecordedClips() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let rootPath = environment["RALLYIQ_COURT_CLIPS"], !rootPath.isEmpty else {
            throw XCTSkip("Set RALLYIQ_COURT_CLIPS to a directory of court clips to run the replay.")
        }
        let colour = try FrameColour(environment["RALLYIQ_COURT_COLOR"].flatMap { $0.isEmpty ? nil : $0 } ?? "709")
        guard VisionCourtKeypointDetector().isAvailable else {
            return XCTFail("No court model in the app bundle; run scripts/fetch-court-model first.")
        }

        let interval = LiveVisionEngine.courtDetectionInterval(for: ThermalCadence(tier: .nominal))
        let clips = try ReplayClip.load(root: URL(fileURLWithPath: rootPath))
        XCTAssertFalse(clips.isEmpty, "No clips with a cal.json under \(rootPath)")

        var reports: [ClipReport] = []
        for clip in clips {
            let report = try await replay(clip, colour: colour, interval: interval)
            print("COURT-REPLAY " + report.line)
            reports.append(report)
        }

        let outputDirectory = environment["RALLYIQ_COURT_REPLAY_OUT"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
            ?? FileManager.default.temporaryDirectory
        let outputURL = outputDirectory
            .appendingPathComponent("court-replay-\(URL(fileURLWithPath: rootPath).lastPathComponent).json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(ReplayOutput(colour: colour.rawValue, intervalSeconds: interval, clips: reports))
            .write(to: outputURL)
        print("COURT-REPLAY report: \(outputURL.path)")

        // The app records a court only in landscape (`LiveCourtCaptureView`), so a portrait clip is
        // reported but not held to the guard.
        for report in reports where !report.isPortrait {
            XCTAssertNotNil(report.framesToLock, "\(report.clip) did not lock within \(frameBudget) frames")
            if let worst = report.floorErrorWorstM {
                XCTAssertLessThan(worst, worstFloorErrorBoundM, "\(report.clip) locked the wrong court")
            }
        }
    }

    // MARK: - Replay

    private func replay(_ clip: ReplayClip, colour: FrameColour, interval: TimeInterval) async throws -> ClipReport {
        let buffers = try clip.frames.map { try Self.cameraPixelBuffer(contentsOf: $0, colour: colour) }
        let truth = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: clip.truthLandmarksPx), "\(clip.name) truth")

        // Built and fed exactly as `LiveVisionEngine.startCourtAnalyzers` does.
        let feed = CourtAutoCalibrationFeed()
        var lockedFit: CourtCalibrationFit?
        var framesFed = 0
        var lastDebugLine = ""
        var inferenceSeconds = 0.0
        while lockedFit == nil, framesFed < frameBudget {
            let pixelBuffer = buffers[framesFed % buffers.count]
            let frame = CameraFrame(pixelBuffer: pixelBuffer, time: Double(framesFed) * interval, orientation: .up)
            let sourceSize = CGSize(
                width: CVPixelBufferGetWidth(frame.pixelBuffer),
                height: CVPixelBufferGetHeight(frame.pixelBuffer)
            )
            let start = Date()
            let output = await feed.process(frame, sourceSize: sourceSize)
            inferenceSeconds += Date().timeIntervalSince(start)
            framesFed += 1
            lastDebugLine = output.debugLine
            if let fit = output.fit, !output.isRecheckingHeldFit { lockedFit = fit }
        }

        let parityDetector = VisionCourtKeypointDetector(minimumKeypointConfidence: 0)
        var parity: [String: [String: [Double]]] = [:]
        for index in parityFrameIndices where index < buffers.count {
            let frame = CameraFrame(pixelBuffer: buffers[index], time: 0, orientation: .up)
            let observation = try await parityDetector.detect(in: frame)
            let width = Double(CVPixelBufferGetWidth(buffers[index]))
            let height = Double(CVPixelBufferGetHeight(buffers[index]))
            var keypoints: [String: [Double]] = [:]
            for (landmark, keypoint) in observation?.keypoints ?? [:] {
                keypoints[landmark.rawValue] = [keypoint.position.x * width, keypoint.position.y * height, keypoint.confidence]
            }
            parity[clip.frames[index].lastPathComponent] = keypoints
        }

        let floorError = lockedFit.map { Self.floorErrorM(locked: $0.homography, truth: truth.homography) }
        return ClipReport(
            clip: clip.name,
            isPortrait: CVPixelBufferGetHeight(buffers[0]) > CVPixelBufferGetWidth(buffers[0]),
            framesToLock: lockedFit == nil ? nil : framesFed,
            secondsToLock: lockedFit == nil ? nil : Double(framesFed - 1) * interval,
            quality: lockedFit?.quality.rawValue,
            inliers: lockedFit?.inliers.count,
            reprojectionErrorPx: lockedFit?.reprojectionErrorPx,
            floorErrorMeanM: floorError?.mean,
            floorErrorWorstM: floorError?.worst,
            meanFrameSeconds: inferenceSeconds / Double(max(framesFed, 1)),
            lastDebugLine: lastDebugLine,
            parityKeypoints: parity
        )
    }

    // MARK: - Floor error

    /// Floor positions spread over the court, in metres — the probes of `floor_error_m` in
    /// `training/court/eval_court.py`, so the two sides report the same number.
    static let floorProbesM: [SIMD2<Double>] = [0.8, 3.2, 5.6].flatMap { x in
        [1.5, 4.0, 5.44, 7.0, 9.0].map { y in SIMD2(x, y) }
    }

    /// How far a locked court misplaces a Player on the floor, in metres. Each probe's pixel under
    /// the true court is mapped back to the floor through the locked court, as the app maps a
    /// Player's feet.
    static func floorErrorM(locked: CourtHomography, truth: CourtHomography) -> (mean: Double, worst: Double) {
        let errors = floorProbesM.map { probe in
            simd_distance(locked.courtMeters(forPixel: truth.pixel(forCourtMeters: probe)), probe)
        }
        return (errors.reduce(0, +) / Double(errors.count), errors.max() ?? 0)
    }

    // MARK: - Frames

    /// A JPEG decoded into an IOSurface-backed 32BGRA buffer, the format `LiveCamera` asks
    /// AVCapture for. The decoded bytes are copied unconverted (the context uses the image's own
    /// colour space) and the buffer carries the colour tags `colour` names.
    private static func cameraPixelBuffer(contentsOf url: URL, colour: FrameColour) throws -> CVPixelBuffer {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ReplayError.unreadableFrame(url.lastPathComponent)
        }
        var created: CVPixelBuffer?
        let attributes: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        guard CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA,
                                  attributes as CFDictionary, &created) == kCVReturnSuccess,
              let buffer = created else {
            throw ReplayError.unreadableFrame(url.lastPathComponent)
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: image.width,
            height: image.height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: image.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ) else {
            throw ReplayError.unreadableFrame(url.lastPathComponent)
        }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        colour.tag(buffer)
        return buffer
    }
}

/// The colour tags a replayed frame carries, standing in for the tags AVCapture attaches.
private enum FrameColour: String {
    case rec709 = "709"
    case sRGB = "srgb"
    case displayP3 = "p3"
    case none

    init(_ raw: String) throws {
        guard let value = FrameColour(rawValue: raw) else { throw ReplayError.unknownColour(raw) }
        self = value
    }

    func tag(_ buffer: CVPixelBuffer) {
        let primaries: CFString
        let transfer: CFString
        switch self {
        case .none:
            return
        case .rec709:
            primaries = kCVImageBufferColorPrimaries_ITU_R_709_2
            transfer = kCVImageBufferTransferFunction_ITU_R_709_2
        case .sRGB:
            primaries = kCVImageBufferColorPrimaries_ITU_R_709_2
            transfer = kCVImageBufferTransferFunction_sRGB
        case .displayP3:
            primaries = kCVImageBufferColorPrimaries_P3_D65
            transfer = kCVImageBufferTransferFunction_sRGB
        }
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, primaries, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, transfer, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
    }
}

private enum ReplayError: Error {
    case unreadableFrame(String)
    case unknownColour(String)
    case badCalibration(String)
}

/// One fixed-camera clip on disk: its frames in time order and its hand-measured landmarks.
private struct ReplayClip {
    var name: String
    var frames: [URL]
    var truthLandmarksPx: [CalibrationLandmark: CourtPoint]

    static func load(root: URL) throws -> [ReplayClip] {
        let directories = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("cal.json").path) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        return try directories.map { directory in
            let frames = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension.lowercased() == "jpg" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            let data = try Data(contentsOf: directory.appendingPathComponent("cal.json"))
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let landmarks = json["landmarks_px"] as? [String: Any] else {
                throw ReplayError.badCalibration(directory.lastPathComponent)
            }
            var truth: [CalibrationLandmark: CourtPoint] = [:]
            for (key, value) in landmarks {
                guard let landmark = CalibrationLandmark(rawValue: key),
                      let point = value as? [Double], point.count == 2 else { continue }
                truth[landmark] = CourtPoint(x: point[0], y: point[1])
            }
            return ReplayClip(name: directory.lastPathComponent, frames: frames, truthLandmarksPx: truth)
        }
    }
}

private struct ClipReport: Encodable {
    var clip: String
    var isPortrait: Bool
    var framesToLock: Int?
    var secondsToLock: Double?
    var quality: String?
    var inliers: Int?
    var reprojectionErrorPx: Double?
    var floorErrorMeanM: Double?
    var floorErrorWorstM: Double?
    var meanFrameSeconds: Double
    var lastDebugLine: String
    /// Frame file name → landmark → `[x, y, confidence]` in source pixels.
    var parityKeypoints: [String: [String: [Double]]]

    var line: String {
        guard let framesToLock, let secondsToLock, let quality, let reprojectionErrorPx,
              let floorErrorMeanM, let floorErrorWorstM else {
            return "\(clip) NO LOCK\(isPortrait ? " (portrait)" : "") | \(lastDebugLine)"
        }
        return String(
            format: "%@ lock frames=%d seconds=%.2f quality=%@ inliers=%d reproj=%.2fpx floor mean=%.1fcm worst=%.1fcm frame=%.0fms",
            clip, framesToLock, secondsToLock, quality, inliers ?? 0, reprojectionErrorPx,
            floorErrorMeanM * 100, floorErrorWorstM * 100, meanFrameSeconds * 1000
        )
    }
}

private struct ReplayOutput: Encodable {
    var colour: String
    var intervalSeconds: Double
    var clips: [ClipReport]
}
