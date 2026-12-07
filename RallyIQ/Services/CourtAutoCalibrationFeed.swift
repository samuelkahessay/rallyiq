import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

struct CourtAutoCalibrationFeedOutput: Sendable, Equatable {
    /// The fit to DRAW. During a re-check this is the held (possibly stale) fit so the overlay
    /// does not flicker while the calibrator re-verifies.
    var fit: CourtCalibrationFit?
    /// True while `fit` is a held lock under re-verification. Consumers that act on court
    /// coordinates (player tracking, metrics) should pause rather than trust a fit that may
    /// belong to a bumped tripod; drawing consumers can keep rendering it.
    var isRecheckingHeldFit: Bool = false
    var debugLine: String
    /// What the line refiner did at the last lock or swap.
    var lineRefinement: CourtLineRefinement?
}

final class CourtAutoCalibrationFeed: @unchecked Sendable {
    private let calibrator: CourtCalibrator
    private let modelAvailable: Bool

    convenience init(configuration: CourtCalibrator.Configuration = .init()) {
        let detector = VisionCourtKeypointDetector()
        self.init(
            detector: detector,
            modelAvailable: detector.isAvailable,
            configuration: configuration
        )
    }

    init(
        detector: CourtKeypointDetecting,
        modelAvailable: Bool,
        configuration: CourtCalibrator.Configuration = .init()
    ) {
        self.calibrator = CourtCalibrator(detector: detector, configuration: configuration)
        self.modelAvailable = modelAvailable
    }

    /// Forget any lock/accumulation — see `CourtCalibrator.reset()`.
    func reset() async {
        await calibrator.reset()
    }

    func process(
        pixelBuffer: CVPixelBuffer,
        time: TimeInterval,
        orientation: CGImagePropertyOrientation = .up,
        sourceSize explicitSourceSize: CGSize? = nil
    ) async -> CourtAutoCalibrationFeedOutput {
        // The detector reports keypoints normalized against the display-oriented frame, so the
        // default sourceSize must swap dimensions for the 90-degree orientations to match.
        let sourceSize = explicitSourceSize ?? Self.orientedSourceSize(
            of: pixelBuffer,
            orientation: orientation
        )
        let frame = CameraFrame(pixelBuffer: pixelBuffer, time: time, orientation: orientation)
        return await process(frame, sourceSize: sourceSize)
    }

    func process(_ frame: CameraFrame, sourceSize: CGSize) async -> CourtAutoCalibrationFeedOutput {
        let state = await calibrator.ingest(frame, sourceSize: sourceSize)
        let snapshot = await calibrator.debugSnapshot()
        let fit: CourtCalibrationFit?
        var isRecheckingHeldFit = false
        switch state {
        case .locked(let lockedFit):
            fit = lockedFit
        case .rechecking(let heldFit):
            fit = heldFit
            isRecheckingHeldFit = true
        case .idle, .warmingUp, .fallbackRequired:
            fit = nil
        }
        return CourtAutoCalibrationFeedOutput(
            fit: fit,
            isRecheckingHeldFit: isRecheckingHeldFit,
            debugLine: Self.debugLine(
                modelAvailable: modelAvailable,
                frameSize: sourceSize,
                snapshot: snapshot
            ),
            lineRefinement: snapshot.lineRefinement
        )
    }

    /// The buffer's display-oriented size: the 90-degree orientations swap width and height.
    static func orientedSourceSize(
        of pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation
    ) -> CGSize {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored:
            return CGSize(width: height, height: width)
        default:
            return CGSize(width: width, height: height)
        }
    }

    static func debugLine(modelAvailable: Bool, frameSize: CGSize, snapshot: CalibratorDebug) -> String {
        let state: String
        switch snapshot.state {
        case .idle: state = "idle"
        case .warmingUp(let n): state = "warm\(n)"
        case .locked(let fit): state = "LOCK(\(fit.quality))"
        case .rechecking(let held): state = "RECHECK(\(held.quality))"
        case .fallbackRequired: state = "fallback"
        }
        let err = snapshot.reprojErrorPx >= 0 ? String(format: "%.0f", snapshot.reprojErrorPx) : "-"
        let lines = snapshot.lineRefinement.map { $0.accepted ? " lines:ok" : " lines:no" } ?? ""
        return "model:\(modelAvailable ? "ON" : "OFF") "
            + "\(Int(frameSize.width))x\(Int(frameSize.height)) "
            + "kp:\(snapshot.acceptedKeypoints)/\(snapshot.rawKeypoints) "
            + "med:\(snapshot.medianLandmarks) err:\(err) \(state)\(lines)"
    }
}
