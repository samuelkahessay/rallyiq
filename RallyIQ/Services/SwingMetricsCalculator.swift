import Foundation

/// Computes squash-specific `SwingMetrics` from the windowed pose sequence of one
/// swing. Pure value type: every measurement is a deterministic function of the input
/// frames, the racquet hand, and the gravity-up direction, so it is fully unit-testable.
struct SwingMetricsCalculator: Sendable {
    var handedness: PlayerHandedness
    /// Gravity-up direction in screen space; default assumes an upright, unrolled image.
    var upDirection: PlanarVector

    init(handedness: PlayerHandedness = .right, upDirection: PlanarVector = PlanarVector(x: 0, y: -1)) {
        self.handedness = handedness
        self.upDirection = upDirection.normalized()
    }

    func metrics(window: SwingObservationWindow, frames: [PoseFrame]) -> SwingMetrics {
        let times = window.phaseTimes
        let prepTime = times[.prep] ?? times[.downswing] ?? window.timeRange.lowerBound
        let downswingStart = times[.downswing] ?? prepTime
        let contactTime = times[.contact] ?? window.timeRange.upperBound
        let followStart = times[.followThrough] ?? contactTime

        let prepFrame = nearestFrame(to: prepTime, in: frames)
        let contactFrame = nearestFrame(to: contactTime, in: frames)
        let downswingFrames = frames.filter { $0.time >= downswingStart - 1e-6 && $0.time <= contactTime + 1e-6 }
        let followFrames = frames.filter { $0.time >= followStart - 1e-6 }

        let torso = contactFrame?.torsoLength ?? prepFrame?.torsoLength ?? 1.0

        return SwingMetrics(
            prepHeight: prepHeight(prepFrame, torso: torso),
            prepEarliness: max(0, downswingStart - prepTime),
            elbowPrepAngle: elbowAngle(prepFrame),
            wristCockAngle: wristCock(prepFrame ?? contactFrame, fallback: downswingFrames),
            shoulderRotationProxy: shoulderRotation(prepFrame, contactFrame),
            swingPlaneFlatness: planeFlatness(downswingFrames, torso: torso),
            pathSmoothness: pathSmoothness(downswingFrames),
            followThroughExtension: followThroughExtension(followFrames, torso: torso),
            lungeDepth: lungeDepth(prepFrame, contactFrame, torso: torso),
            contactPoint: contactPoint(contactFrame, torso: torso),
            peakWristSpeed: peakWristSpeed(downswingFrames, torso: torso)
        )
    }

    // MARK: - Individual metrics

    private func prepHeight(_ frame: PoseFrame?, torso: Double) -> Double {
        guard let frame,
              let wrist = frame.point(handedness.racquetWrist),
              let hips = frame.hipCenter else { return 0 }
        return (wrist - hips).dot(upDirection) / torso
    }

    private func elbowAngle(_ frame: PoseFrame?) -> Double {
        guard let frame,
              let shoulder = frame.point(handedness.racquetShoulder),
              let elbow = frame.point(handedness.racquetElbow),
              let wrist = frame.point(handedness.racquetWrist) else { return 0 }
        return interiorAngleDegrees(vertex: elbow, a: shoulder, b: wrist)
    }

    private func wristCock(_ frame: PoseFrame?, fallback: [PoseFrame]) -> Double? {
        let candidates = [frame].compactMap { $0 } + fallback
        for frame in candidates {
            guard let hand = frame.hand,
                  let elbow = frame.point(handedness.racquetElbow) else { continue }
            let forearm = hand.wrist.location - elbow
            let handVector = hand.middleMCP.location - hand.wrist.location
            let denom = forearm.length * handVector.length
            guard denom > 1e-6 else { continue }
            let cosine = max(-1, min(1, forearm.dot(handVector) / denom))
            return acos(cosine) * 180 / .pi
        }
        return nil
    }

    private func shoulderRotation(_ prep: PoseFrame?, _ contact: PoseFrame?) -> Double {
        guard let a = shoulderLineAngle(prep), let b = shoulderLineAngle(contact) else { return 0 }
        var diff = abs(b - a).truncatingRemainder(dividingBy: 360)
        if diff > 180 { diff = 360 - diff }
        return diff
    }

    private func shoulderLineAngle(_ frame: PoseFrame?) -> Double? {
        guard let frame,
              let left = frame.point(.leftShoulder),
              let right = frame.point(.rightShoulder) else { return nil }
        let v = right - left
        return atan2(v.y, v.x) * 180 / .pi
    }

    private func planeFlatness(_ frames: [PoseFrame], torso: Double) -> Double {
        let points = frames.compactMap { $0.point(handedness.racquetWrist) }
        guard points.count >= 3 else { return 0 }
        let n = Double(points.count)
        let centroid = points.reduce(PlanarVector.zero, +) * (1.0 / n)
        var sxx = 0.0, syy = 0.0, sxy = 0.0
        for p in points {
            let d = p - centroid
            sxx += d.x * d.x
            syy += d.y * d.y
            sxy += d.x * d.y
        }
        // Major-axis angle of the point cloud, then RMS perpendicular residual.
        let axisAngle = 0.5 * atan2(2 * sxy, sxx - syy)
        let perp = PlanarVector(x: -sin(axisAngle), y: cos(axisAngle))
        var sumSq = 0.0
        for p in points {
            let residual = (p - centroid).dot(perp)
            sumSq += residual * residual
        }
        return (sumSq / n).squareRoot() / torso
    }

    /// Accumulated change of wrist-velocity direction across the downswing, mapped to a
    /// bounded 0...1 smoothness score (1 = a straight, smooth path).
    private func pathSmoothness(_ frames: [PoseFrame]) -> Double {
        let samples = frames.compactMap { frame -> (TimeInterval, PlanarVector)? in
            frame.point(handedness.racquetWrist).map { (frame.time, $0) }
        }
        guard samples.count >= 3 else { return 1 }
        var velocities: [PlanarVector] = []
        for i in 1..<samples.count {
            let dt = samples[i].0 - samples[i - 1].0
            guard dt > 1e-5 else { continue }
            velocities.append((samples[i].1 - samples[i - 1].1) * (1.0 / dt))
        }
        guard velocities.count >= 2 else { return 1 }
        var totalAngle = 0.0
        for i in 1..<velocities.count {
            let a = velocities[i - 1]
            let b = velocities[i]
            let denom = a.length * b.length
            guard denom > 1e-9 else { continue }
            let cosine = max(-1, min(1, a.dot(b) / denom))
            totalAngle += acos(cosine)
        }
        return exp(-totalAngle / 1.5)
    }

    private func followThroughExtension(_ frames: [PoseFrame], torso: Double) -> Double {
        var maxReach = 0.0
        for frame in frames {
            guard let wrist = frame.point(handedness.racquetWrist),
                  let shoulder = frame.point(handedness.racquetShoulder) ?? frame.shoulderCenter else { continue }
            maxReach = max(maxReach, (wrist - shoulder).length / torso)
        }
        return maxReach
    }

    private func lungeDepth(_ prep: PoseFrame?, _ contact: PoseFrame?, torso: Double) -> Double? {
        guard let prepHips = prep?.hipCenter, let contactHips = contact?.hipCenter else { return nil }
        // Positive when the hips dropped (moved against gravity-up) from prep to contact.
        return (prepHips - contactHips).dot(upDirection) / torso
    }

    private func contactPoint(_ frame: PoseFrame?, torso: Double) -> ContactPointEstimate? {
        guard let frame,
              let wrist = frame.point(handedness.racquetWrist),
              let hips = frame.hipCenter,
              let left = frame.point(.leftShoulder),
              let right = frame.point(.rightShoulder) else { return nil }
        let lateralAxis = handedness == .right
            ? (right - left).normalized()
            : (left - right).normalized()
        let offset = wrist - hips
        return ContactPointEstimate(
            lateralOffset: offset.dot(lateralAxis) / torso,
            height: offset.dot(upDirection) / torso
        )
    }

    private func peakWristSpeed(_ frames: [PoseFrame], torso: Double) -> Double {
        let samples = frames.compactMap { frame -> (TimeInterval, PlanarVector)? in
            frame.point(handedness.racquetWrist).map { (frame.time, $0) }
        }
        guard samples.count >= 2 else { return 0 }
        var peak = 0.0
        for i in 1..<samples.count {
            let dt = samples[i].0 - samples[i - 1].0
            guard dt > 1e-5 else { continue }
            let speed = (samples[i].1 - samples[i - 1].1).length / dt / torso
            peak = max(peak, speed)
        }
        return peak
    }

    // MARK: - Helpers

    private func nearestFrame(to time: TimeInterval, in frames: [PoseFrame]) -> PoseFrame? {
        frames.min { abs($0.time - time) < abs($1.time - time) }
    }
}

/// Running mean/standard-deviation of the swing metrics that drive coaching deviation
/// detection. Uses Welford's algorithm so it updates in O(1) per swing.
struct SwingMetricsBaseline: Sendable, Equatable {
    private(set) var count = 0
    private var stats: [MetricKey: RunningStat] = [:]

    enum MetricKey: String, CaseIterable, Sendable {
        case prepHeight, prepEarliness, elbowPrepAngle, pathSmoothness
        case followThroughExtension, peakWristSpeed

        /// The coaching focus area this metric belongs to — bridges a numeric deviation to the
        /// overlay's focusArea vocabulary. Shared by the template coach and the cue-tone resolver.
        var focusArea: String {
            switch self {
            case .prepHeight, .prepEarliness, .elbowPrepAngle: return "prep"
            case .pathSmoothness: return "swing-path"
            case .followThroughExtension: return "follow-through"
            case .peakWristSpeed: return "contact"
            }
        }
    }

    init() {}

    mutating func add(_ metrics: SwingMetrics) {
        count += 1
        for key in MetricKey.allCases {
            stats[key, default: RunningStat()].add(value(of: key, in: metrics))
        }
    }

    func mean(_ key: MetricKey) -> Double { stats[key]?.mean ?? 0 }
    func standardDeviation(_ key: MetricKey) -> Double { stats[key]?.standardDeviation ?? 0 }

    /// Signed z-score of a metric against the baseline, or nil if not yet meaningful.
    func zScore(_ key: MetricKey, in metrics: SwingMetrics) -> Double? {
        guard count >= 3, let stat = stats[key], stat.standardDeviation > 1e-6 else { return nil }
        return (value(of: key, in: metrics) - stat.mean) / stat.standardDeviation
    }

    func value(of key: MetricKey, in metrics: SwingMetrics) -> Double {
        switch key {
        case .prepHeight: return metrics.prepHeight
        case .prepEarliness: return metrics.prepEarliness
        case .elbowPrepAngle: return metrics.elbowPrepAngle
        case .pathSmoothness: return metrics.pathSmoothness
        case .followThroughExtension: return metrics.followThroughExtension
        case .peakWristSpeed: return metrics.peakWristSpeed
        }
    }
}

private struct RunningStat: Sendable, Equatable {
    private(set) var count = 0
    private(set) var mean = 0.0
    private var m2 = 0.0

    mutating func add(_ value: Double) {
        count += 1
        let delta = value - mean
        mean += delta / Double(count)
        m2 += delta * (value - mean)
    }

    var standardDeviation: Double {
        count > 1 ? (m2 / Double(count - 1)).squareRoot() : 0
    }
}
