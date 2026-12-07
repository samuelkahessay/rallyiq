import XCTest
import CoreGraphics
import CoreVideo
import ImageIO
import simd
@testable import RallyIQ

/// Replays recorded court frames through the app's own automatic Court Lock pipeline: the bundled
/// model behind `VisionCourtKeypointDetector`, `CourtCalibrator` with its default configuration, and
/// `CourtAutoCalibrationFeed` called the way `LiveVisionEngine` calls it. The detector is wrapped
/// only to count its calls.
///
/// After the first Court Lock the replay keeps feeding the clip until `recheckTarget` re-checks
/// have finished. The camera never moves within a clip, so a re-check frame that pauses tracking
/// or a swap to a new fit is a false alarm.
///
/// Skipped unless `RALLYIQ_COURT_CLIPS` names a directory of clips. Each clip is a directory of
/// time-ordered JPEG frames from one fixed camera plus a `cal.json` whose `landmarks_px` are
/// hand-measured landmark pixels. Pass the variable through xcodebuild with the runner prefix:
///
///     TEST_RUNNER_RALLYIQ_COURT_CLIPS=<dir> xcodebuild test ... \
///       -only-testing:RallyIQTests/CourtLockReplayTests
///
/// `RALLYIQ_COURT_COLOR` picks the colour tags put on each frame (`709`, the default, `srgb`,
/// `p3`, or `none`) so colour handling can be compared. The test prints one report line per clip:
/// the floor error of the network fit and of the locked fit, which is the line-refined fit when the
/// refiner accepted it. It writes the report to a JSON file whose path it prints, with the
/// detector's raw keypoints on a few frames per clip for `training/court/compare_swift_parity.py`.
/// Beside it, it writes each clip's frame median as a PNG, the image the line refiner read, for
/// `training/court/compare_refine_parity.py`. The files go in `RALLYIQ_COURT_REPLAY_OUT` when set,
/// else the test's temporary directory, which the simulator clears on the next install.
final class CourtLockReplayTests: XCTestCase {
    /// Frames fed before a clip counts as never locking: five passes over a 30-frame clip.
    private let frameBudget = 150
    /// Loose regression guard on a locked court's worst floor error, in metres: twice the worst
    /// probe error of the Python reference on the held-out clips (24.7 cm). A Swift-side bug
    /// such as a flipped axis or a mis-scaled letterbox misplaces the court by metres, not by this.
    private let worstFloorErrorBoundM = 0.50
    /// Re-checks to run after the first Court Lock.
    private let recheckTarget = 5
    /// Frames fed after the first Court Lock before the re-check phase gives up. A re-check comes
    /// every `recheckInterval` (5 s, about 28 frames) and lasts about 10 frames.
    private let recheckFrameBudget = 600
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

        let outputDirectory = environment["RALLYIQ_COURT_REPLAY_OUT"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
            ?? FileManager.default.temporaryDirectory
        let runName = "court-replay-\(URL(fileURLWithPath: rootPath).lastPathComponent)"
        var reports: [ClipReport] = []
        for clip in clips {
            let report = try await replay(clip, colour: colour, interval: interval,
                                          medianURL: outputDirectory.appendingPathComponent("\(runName)-\(clip.name)-median.png"))
            print("COURT-REPLAY " + report.line)
            reports.append(report)
        }

        let outputURL = outputDirectory.appendingPathComponent("\(runName).json")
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
            guard let recheck = report.recheck else { continue }
            XCTAssertGreaterThanOrEqual(recheck.finished, recheckTarget, "\(report.clip) finished too few re-checks")
            XCTAssertEqual(recheck.swaps, 0, "\(report.clip) swapped fits on a still camera")
            XCTAssertFalse(recheck.fellBack, "\(report.clip) dropped its Court Lock on a still camera")
        }
    }

    // MARK: - Replay

    private func replay(
        _ clip: ReplayClip,
        colour: FrameColour,
        interval: TimeInterval,
        medianURL: URL
    ) async throws -> ClipReport {
        let buffers = try clip.frames.map { try Self.cameraPixelBuffer(contentsOf: $0, colour: colour) }
        let truth = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: clip.truthLandmarksPx), "\(clip.name) truth")

        // Fed exactly as `LiveVisionEngine.startCourtAnalyzers` does.
        let detector = CountingCourtKeypointDetector(VisionCourtKeypointDetector())
        let feed = CourtAutoCalibrationFeed(detector: detector, modelAvailable: true)
        var framesFed = 0
        func nextFrame() -> (frame: CameraFrame, sourceSize: CGSize) {
            let pixelBuffer = buffers[framesFed % buffers.count]
            let frame = CameraFrame(pixelBuffer: pixelBuffer, time: Double(framesFed) * interval, orientation: .up)
            let sourceSize = CGSize(
                width: CVPixelBufferGetWidth(frame.pixelBuffer),
                height: CVPixelBufferGetHeight(frame.pixelBuffer)
            )
            framesFed += 1
            return (frame, sourceSize)
        }
        // Receives the same frames the calibrator copies before it locks, so it holds the same copies.
        var frameCopies = CourtLineFrames()
        var copySeconds = 0.0
        var lockedFit: CourtCalibrationFit?
        var refinement: CourtLineRefinement?
        var lastDebugLine = ""
        var inferenceSeconds = 0.0
        while lockedFit == nil, framesFed < frameBudget {
            let (frame, sourceSize) = nextFrame()
            copySeconds += timed { frameCopies.offer(frame) }.seconds
            let start = Date()
            let output = await feed.process(frame, sourceSize: sourceSize)
            inferenceSeconds += Date().timeIntervalSince(start)
            lastDebugLine = output.debugLine
            if let fit = output.fit, !output.isRecheckingHeldFit {
                lockedFit = fit
                refinement = output.lineRefinement
            }
        }

        // Time the median and the refiner on their own, and check the calibrator refined the same image.
        var refinerTiming: RefinerTiming?
        let median = timed { frameCopies.median() }
        if let refinement, let image = median.value {
            let rerun = timed { CourtLineRefiner.refine(refinement.input, in: image) }
            XCTAssertEqual(rerun.value, refinement, "\(clip.name): the replay's median differs from the calibrator's")
            try Self.writePNG(image, to: medianURL)
            refinerTiming = RefinerTiming(
                frameCopies: frameCopies.count,
                offerSeconds: copySeconds,
                medianSeconds: median.seconds,
                refineSeconds: rerun.seconds,
                medianImage: medianURL.lastPathComponent
            )
        }
        let framesToLock = framesFed

        // Re-check phase. Once locked, the calibrator calls the detector only during a re-check,
        // so a frame that calls it after a frame that did not starts a new re-check.
        var recheck: RecheckReport?
        if var drawn = lockedFit {
            var tally = RecheckReport()
            var callsSoFar = await detector.calls
            var detectedLastFrame = false
            while framesFed < framesToLock + recheckFrameBudget {
                let (frame, sourceSize) = nextFrame()
                let output = await feed.process(frame, sourceSize: sourceSize)
                let calls = await detector.calls
                let detected = calls > callsSoFar
                callsSoFar = calls
                if detected, !detectedLastFrame { tally.rechecks += 1 }
                if !detected, detectedLastFrame { tally.finished += 1 }
                detectedLastFrame = detected
                if output.isRecheckingHeldFit {
                    tally.pausedFrames += 1
                    if tally.pausedDebugLines.count < 5 { tally.pausedDebugLines.append(output.debugLine) }
                }
                guard let fit = output.fit else {
                    tally.fellBack = true
                    tally.pausedDebugLines.append(output.debugLine)
                    break
                }
                if fit != drawn {
                    tally.swaps += 1
                    drawn = fit
                }
                if tally.finished >= recheckTarget { break }
            }
            let finalError = Self.floorErrorM(locked: drawn.homography, truth: truth.homography)
            tally.finalFloorErrorMeanM = finalError.mean
            tally.finalFloorErrorWorstM = finalError.worst
            recheck = tally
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
        let networkFloorError = refinement.map { Self.floorErrorM(locked: $0.input, truth: truth.homography) }
        return ClipReport(
            clip: clip.name,
            isPortrait: CVPixelBufferGetHeight(buffers[0]) > CVPixelBufferGetWidth(buffers[0]),
            framesToLock: lockedFit == nil ? nil : framesToLock,
            secondsToLock: lockedFit == nil ? nil : Double(framesToLock - 1) * interval,
            quality: lockedFit?.quality.rawValue,
            inliers: lockedFit?.inliers.count,
            reprojectionErrorPx: lockedFit?.reprojectionErrorPx,
            floorErrorMeanM: floorError?.mean,
            floorErrorWorstM: floorError?.worst,
            networkFloorErrorMeanM: networkFloorError?.mean,
            networkFloorErrorWorstM: networkFloorError?.worst,
            lineRefinement: refinement.map(LineRefinementReport.init),
            refinerTiming: refinerTiming,
            meanFrameSeconds: inferenceSeconds / Double(max(framesToLock, 1)),
            lastDebugLine: lastDebugLine,
            recheck: recheck,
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

    private func timed<T>(_ body: () -> T) -> (value: T, seconds: Double) {
        let start = Date()
        let value = body()
        return (value, Date().timeIntervalSince(start))
    }

    private static func writePNG(_ image: CourtLineImage, to url: URL) throws {
        guard let provider = CGDataProvider(data: Data(image.pixels) as CFData),
              let cgImage = CGImage(
                width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 24,
                bytesPerRow: image.width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: provider,
                decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
            throw ReplayError.unwritableMedian(url.lastPathComponent)
        }
        CGImageDestinationAddImage(destination, cgImage, nil)
        guard CGImageDestinationFinalize(destination) else { throw ReplayError.unwritableMedian(url.lastPathComponent) }
    }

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
    case unwritableMedian(String)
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
    /// Floor error of the locked fit: the line-refined fit when the refiner accepted it.
    var floorErrorMeanM: Double?
    var floorErrorWorstM: Double?
    /// Floor error of the network fit the refiner started from.
    var networkFloorErrorMeanM: Double?
    var networkFloorErrorWorstM: Double?
    var lineRefinement: LineRefinementReport?
    var refinerTiming: RefinerTiming?
    var meanFrameSeconds: Double
    var lastDebugLine: String
    var recheck: RecheckReport?
    /// Frame file name → landmark → `[x, y, confidence]` in source pixels.
    var parityKeypoints: [String: [String: [Double]]]

    var line: String {
        guard let framesToLock, let secondsToLock, let quality, let reprojectionErrorPx,
              let floorErrorMeanM, let floorErrorWorstM else {
            return "\(clip) NO LOCK\(isPortrait ? " (portrait)" : "") | \(lastDebugLine)"
        }
        var line = String(
            format: "%@ lock frames=%d seconds=%.2f quality=%@ inliers=%d reproj=%.2fpx floor mean=%.1fcm worst=%.1fcm frame=%.0fms",
            clip, framesToLock, secondsToLock, quality, inliers ?? 0, reprojectionErrorPx,
            floorErrorMeanM * 100, floorErrorWorstM * 100, meanFrameSeconds * 1000
        )
        if let lineRefinement, let networkFloorErrorMeanM, let networkFloorErrorWorstM {
            let timing = refinerTiming.map {
                String(format: " copies=%d copying=%.0fms median=%.0fms refine=%.0fms",
                       $0.frameCopies, $0.offerSeconds * 1000, $0.medianSeconds * 1000, $0.refineSeconds * 1000)
            } ?? ""
            line += String(
                format: " | network mean=%.1fcm worst=%.1fcm lines=%@%@",
                networkFloorErrorMeanM * 100, networkFloorErrorWorstM * 100,
                lineRefinement.accepted ? "ok" : "rejected (\(lineRefinement.reason))", timing
            )
        }
        return line + (recheck.map { " | " + $0.line } ?? "")
    }
}

/// What the re-checks after the first Court Lock did on a clip from a still camera.
private struct RecheckReport: Encodable {
    var rechecks = 0
    var finished = 0
    /// Re-check frames that drew the held fit but paused tracking (`.rechecking`).
    var pausedFrames = 0
    var swaps = 0
    var fellBack = false
    var finalFloorErrorMeanM = 0.0
    var finalFloorErrorWorstM = 0.0
    var pausedDebugLines: [String] = []

    var line: String {
        String(
            format: "rechecks=%d paused=%d swaps=%d%@ final floor mean=%.1fcm worst=%.1fcm",
            rechecks, pausedFrames, swaps, fellBack ? " FELL BACK" : "",
            finalFloorErrorMeanM * 100, finalFloorErrorWorstM * 100
        )
    }
}

/// The real detector, counting its calls. Once locked, the calibrator calls the detector only
/// while it re-checks, so the count shows when each re-check starts and ends.
private actor CountingCourtKeypointDetector: CourtKeypointDetecting {
    private let inner: VisionCourtKeypointDetector
    private(set) var calls = 0

    init(_ inner: VisionCourtKeypointDetector) {
        self.inner = inner
    }

    func detect(in frame: CameraFrame) async throws -> CourtKeypointObservation? {
        calls += 1
        return try await inner.detect(in: frame)
    }
}

private struct LineRefinementReport: Encodable {
    var accepted: Bool
    var reason: String
    /// Row-major court-to-pixel matrices.
    var networkHomography: [Double]
    var refinedHomography: [Double]
    var samplesPerLine: [String: Int]
    var medianResidualBeforePx: Double?
    var medianResidualAfterPx: Double?
    var leaveOneOutShiftM: [String: Double]
    var maxLandmarkShiftPx: Double?

    init(_ refinement: CourtLineRefinement) {
        accepted = refinement.accepted
        reason = refinement.reason
        networkHomography = Matrix3(refinement.input.courtToPixel).m
        refinedHomography = Matrix3(refinement.homography.courtToPixel).m
        samplesPerLine = refinement.samplesPerLine
        medianResidualBeforePx = refinement.medianResidualBeforePx
        medianResidualAfterPx = refinement.medianResidualAfterPx
        leaveOneOutShiftM = refinement.leaveOneOutShiftM.mapValues { $0.isFinite ? $0 : -1 }
        maxLandmarkShiftPx = refinement.maxLandmarkShiftPx
    }
}

private struct RefinerTiming: Encodable {
    var frameCopies: Int
    /// Time spent offering every frame before the lock to the copies, most of it copying.
    var offerSeconds: Double
    var medianSeconds: Double
    var refineSeconds: Double
    /// File name of the median PNG, beside the report.
    var medianImage: String
}

private struct ReplayOutput: Encodable {
    var colour: String
    var intervalSeconds: Double
    var clips: [ClipReport]
}
