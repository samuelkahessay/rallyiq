import CoreGraphics
import CoreVideo
import Foundation

/// Seam over the on-device pose models so the engine can be unit-tested with a fake
/// estimator and the Vision implementation stays in one isolated file.
protocol PoseEstimating: Sendable {
    func bodyPose(in frame: CameraFrame) async throws -> [SwingBodyJoint: JointPoint]?
    func handPose(in frame: CameraFrame, nearNormalizedPoint wrist: CGPoint) async throws -> HandPoseSnapshot?
}

enum SwingStudioEngineEvent: Sendable {
    case poseFrame(PoseFrame)
    case phaseChanged(SwingPhase)
    case swingDetected(SwingRecord)
    case trackingLost
}

/// Owns the per-frame analysis: pose inference → history buffer → swing detection → metrics
/// → classification, emitting results as an `AsyncStream`. An actor so the capture queue and
/// UI never touch its mutable state; pixel buffers stay on the engine side and only
/// `Sendable` value types cross back to the main actor.
actor SwingAnalysisEngine {
    let events: AsyncStream<SwingStudioEngineEvent>

    private let estimator: any PoseEstimating
    private let classifier: any SwingClassifying
    private let handedness: PlayerHandedness
    private var detector: SwingDetector
    private var buffer = PoseHistoryBuffer()
    private var metricsCalculator: SwingMetricsCalculator
    private var swingIndex = 0
    private var racquetSmoother = RacquetDirectionSmoother()
    private var handPoseTick = 0
    private let continuation: AsyncStream<SwingStudioEngineEvent>.Continuation

    init(
        estimator: any PoseEstimating,
        classifier: any SwingClassifying,
        configuration: SwingDetectorConfiguration = SwingDetectorConfiguration(),
        handedness: PlayerHandedness = .right
    ) {
        self.estimator = estimator
        self.classifier = classifier
        self.handedness = handedness
        self.detector = SwingDetector(configuration: configuration, handedness: handedness)
        self.metricsCalculator = SwingMetricsCalculator(handedness: handedness)
        let (stream, continuation) = AsyncStream<SwingStudioEngineEvent>.makeStream()
        self.events = stream
        self.continuation = continuation
    }

    /// Updates the gravity-up direction used to normalize height/angle metrics as the mount
    /// tilt changes.
    func updateUpDirection(_ up: PlanarVector) {
        metricsCalculator.upDirection = up.normalized()
    }

    func process(_ frame: CameraFrame) async {
        let joints = (try? await estimator.bodyPose(in: frame)) ?? nil
        guard let joints else {
            continuation.yield(.trackingLost)
            return
        }

        // Hand pose is comparatively expensive. Run it every frame while the racquet is actively
        // swinging (so the wrist-cock metric keeps full data), and on a throttled cadence in the
        // other phases so the live overlay still tracks the racquet without starving body-pose
        // detection. The stride widens under thermal pressure. (`detector.phase` reflects the
        // previous frame, which is fine — the phase changes slowly relative to the cadence.)
        handPoseTick &+= 1
        var hand: HandPoseSnapshot?
        if handPoseTick % handPoseStride() == 0, let wrist = joints[handedness.racquetWrist] {
            hand = try? await estimator.handPose(in: frame, nearNormalizedPoint: CGPoint(x: wrist.x, y: wrist.y))
        }

        var pose = PoseFrame(time: frame.time, joints: joints, hand: hand)
        pose.racquetDirection = smoothedRacquetDirection(joints: joints, hand: hand, time: frame.time)
        buffer.append(pose)
        continuation.yield(.poseFrame(pose))

        switch detector.ingest(pose, history: buffer) {
        case .none:
            break
        case .phaseChanged(let phase):
            continuation.yield(.phaseChanged(phase))
        case .swingCompleted(let window):
            let slice = buffer.frames(in: window.timeRange)
            let metrics = metricsCalculator.metrics(window: window, frames: slice)
            let shotType = await classifier.classify(window: window, frames: slice)
            let event = SwingEvent(
                index: swingIndex,
                phaseTimes: window.phaseTimes,
                timeRange: window.timeRange,
                shotType: shotType,
                metrics: metrics
            )
            swingIndex += 1
            let record = SwingRecord(event: event, poses: decimate(slice, minInterval: 1.0 / 30))
            continuation.yield(.swingDetected(record))
        }
    }

    /// Clears the history, detector state, and swing counter — called when practice begins
    /// so detection starts fresh on the recording's time base.
    func reset() {
        detector.reset()
        buffer.reset()
        swingIndex = 0
        racquetSmoother.reset()
        handPoseTick = 0
    }

    func finish() {
        continuation.finish()
    }

    /// How often to run hand pose, by phase: every frame while swinging (the wrist-cock metric
    /// needs it), throttled otherwise, and widened across the thermal tiers so cadence steps up
    /// at `.fair` before the device is fully throttled.
    private func handPoseStride() -> Int {
        let cadence = ThermalCadence.current
        switch detector.phase {
        case .prep, .downswing: return 1
        case .contact, .followThrough: return cadence.stride(base: 2, fair: 3, stressed: 4)
        case .idle: return cadence.stride(base: 5, fair: 6, stressed: 8)
        }
    }

    /// Smoothed racquet-shaft direction for the live/replay overlay. Feeds the smoother a fresh
    /// sample only when the hand was detected this frame; otherwise the smoother holds the last
    /// good direction across the cadence gap (or expires to `nil`).
    private func smoothedRacquetDirection(
        joints: [SwingBodyJoint: JointPoint],
        hand: HandPoseSnapshot?,
        time: TimeInterval
    ) -> PlanarVector? {
        guard let wrist = joints[handedness.racquetWrist], wrist.confidence >= 0.1,
              let elbow = joints[handedness.racquetElbow], elbow.confidence >= 0.1 else {
            return racquetSmoother.update(direction: nil, confidence: 0, time: time)
        }
        let shaft = SwingRacquetGeometry.shaftDirection(hand: hand, wrist: wrist.location, elbow: elbow.location)
        return racquetSmoother.update(
            direction: hand == nil ? nil : shaft.direction,
            confidence: hand == nil ? 0 : shaft.confidence,
            time: time
        )
    }

    private func decimate(_ frames: [PoseFrame], minInterval: TimeInterval) -> [PoseFrame] {
        var result: [PoseFrame] = []
        var lastTime = -TimeInterval.infinity
        for frame in frames where frame.time - lastTime >= minInterval {
            result.append(frame)
            lastTime = frame.time
        }
        return result
    }
}
