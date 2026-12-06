import Foundation

/// Seam for shot-type classification. The v1 implementation is a geometric heuristic; a
/// Create ML action classifier can later be dropped in behind this protocol without
/// touching the detector or the engine.
protocol SwingClassifying: Sendable {
    func classify(window: SwingObservationWindow, frames: [PoseFrame]) async -> SwingShotType
}

/// Classifies forehand vs backhand by where the racquet hand contacts relative to the body
/// midline: on the racquet side is a forehand, across the body is a backhand.
struct HeuristicSwingClassifier: SwingClassifying {
    var handedness: PlayerHandedness

    init(handedness: PlayerHandedness = .right) {
        self.handedness = handedness
    }

    func classify(window: SwingObservationWindow, frames: [PoseFrame]) async -> SwingShotType {
        let contactTime = window.phaseTimes[.contact] ?? window.timeRange.upperBound
        guard let frame = frames.min(by: { abs($0.time - contactTime) < abs($1.time - contactTime) }),
              let wrist = frame.point(handedness.racquetWrist),
              let hips = frame.hipCenter,
              let left = frame.point(.leftShoulder),
              let right = frame.point(.rightShoulder) else {
            return .unknown
        }
        let lateralAxis = handedness == .right
            ? (right - left).normalized()
            : (left - right).normalized()
        let lateralOffset = (wrist - hips).dot(lateralAxis)
        return lateralOffset >= 0 ? .forehand : .backhand
    }
}
