import Foundation

/// Tunable thresholds for the kinematic swing state machine. All lengths are in
/// torso-length units and all rates in torso-lengths/second, so the defaults hold
/// regardless of the player's distance from the camera.
struct SwingDetectorConfiguration: Sendable, Equatable {
    /// Wrist height above the hip line (torso units) that arms a prep.
    var prepHeightEnter: Double = 0.12
    /// Wrist must stay armed at least this long before a downswing counts.
    var minPrepDwell: TimeInterval = 0.10
    /// Wrist speed that starts a downswing.
    var downswingSpeedEnter: Double = 2.2
    /// A downswing must reach at least this peak speed to be a real swing.
    var contactMinPeakSpeed: Double = 3.0
    /// Contact is registered when speed falls to this fraction of the tracked peak.
    var contactDropRatio: Double = 0.55
    /// Follow-through ends when speed drops below this.
    var followThroughEndSpeed: Double = 1.0
    /// Follow-through must settle for at least this long before the swing closes.
    var followThroughDwell: TimeInterval = 0.08
    /// Velocity sampling window.
    var velocityWindow: TimeInterval = 0.05
    /// Abort an in-progress swing if any single phase runs longer than this.
    var maxPhaseDuration: TimeInterval = 2.0
    /// Abort if the racquet wrist stays unreliable longer than this.
    var lostTrackingGrace: TimeInterval = 0.4
    /// Minimum gap between the end of one swing and the arming of the next.
    var refractoryPeriod: TimeInterval = 0.5
    /// Replay padding before the downswing and after the follow-through.
    var prePadding: TimeInterval = 1.2
    var postPadding: TimeInterval = 0.8

    /// Plausible neck→hip torso length (normalized image units) for a full-body capture. Frames
    /// whose torso falls outside `minTorsoLength...maxTorsoLength` are held as unreliable rather
    /// than stepped: a collapsed close-up torso is a tiny normalizer that amplifies jitter into
    /// false contact peaks (the 3→6 counter jump), and an implausibly large torso means the body
    /// is cropped too close to trust. Defaults bracket a player framed from behind at match distance.
    var minTorsoLength: Double = 0.08
    var maxTorsoLength: Double = 0.9

    /// The plausibility band as a range, for `PoseHistoryBuffer.normalizedSpeed`.
    var torsoBand: ClosedRange<Double> { minTorsoLength...maxTorsoLength }

    init() {}
}

/// The windowed result the detector hands back when a swing completes; the engine
/// uses it to slice the pose history and compute metrics.
struct SwingObservationWindow: Sendable, Equatable {
    var phaseTimes: [SwingPhase: TimeInterval]
    var timeRange: ClosedRange<TimeInterval>
}

enum SwingDetectorOutput: Sendable, Equatable {
    case none
    case phaseChanged(SwingPhase)
    case swingCompleted(SwingObservationWindow)
}

/// Pure, mutable state machine that turns a stream of `PoseFrame`s into discrete
/// swings: idle → prep → downswing → contact → followThrough → idle.
struct SwingDetector: Sendable {
    var configuration: SwingDetectorConfiguration
    var handedness: PlayerHandedness

    private(set) var phase: SwingPhase = .idle

    private var armedSince: TimeInterval?
    private var prepConfirmedTime: TimeInterval?
    private var downswingStart: TimeInterval?
    private var peakSpeed: Double = 0
    private var peakSpeedTime: TimeInterval?
    private var contactTime: TimeInterval?
    private var followThroughSettledSince: TimeInterval?
    private var phaseEnteredTime: TimeInterval?
    private var unreliableSince: TimeInterval?
    private var lastSwingEndTime: TimeInterval?

    init(configuration: SwingDetectorConfiguration = SwingDetectorConfiguration(),
         handedness: PlayerHandedness = .right) {
        self.configuration = configuration
        self.handedness = handedness
    }

    mutating func ingest(_ frame: PoseFrame, history: PoseHistoryBuffer) -> SwingDetectorOutput {
        let wrist = handedness.racquetWrist
        let now = frame.time

        // While the racquet wrist is unreliable — missing, or the torso normalizer is out of its
        // plausible band (a collapsed close-up that would amplify jitter into a false contact
        // peak) — hold the current phase rather than stepping the machine on data we can't trust
        // (a 0 speed would otherwise read as a deceleration and register a false contact). Abort
        // only once the grace lapses.
        let wristPoint = frame.point(wrist)
        let torsoTrusted = configuration.torsoBand.contains(frame.torsoLength ?? -1)
        if wristPoint == nil || !torsoTrusted {
            if unreliableSince == nil { unreliableSince = now }
            if phase != .idle,
               let lost = unreliableSince,
               now - lost > configuration.lostTrackingGrace {
                return abortToIdle(at: now)
            }
            return .none
        } else {
            unreliableSince = nil
        }

        // Per-phase timeout guard.
        if phase != .idle,
           let entered = phaseEnteredTime,
           now - entered > configuration.maxPhaseDuration {
            return abortToIdle(at: now)
        }

        let height = wristHeightAboveHips(frame)
        let speed = history.normalizedSpeed(
            of: wrist,
            at: now,
            window: configuration.velocityWindow,
            torsoBand: configuration.torsoBand
        ) ?? 0

        switch phase {
        case .idle:
            return stepIdle(now: now, height: height, speed: speed)
        case .prep:
            return stepPrep(now: now, height: height, speed: speed)
        case .downswing:
            return stepDownswing(now: now, speed: speed)
        case .contact:
            return enter(.followThrough, at: now)
        case .followThrough:
            return stepFollowThrough(now: now, speed: speed)
        }
    }

    mutating func reset() {
        phase = .idle
        clearSwingState()
        lastSwingEndTime = nil
    }

    // MARK: - Phase steps

    private mutating func stepIdle(now: TimeInterval, height: Double?, speed: Double) -> SwingDetectorOutput {
        if let last = lastSwingEndTime, now - last < configuration.refractoryPeriod {
            return .none
        }
        guard let height, height >= configuration.prepHeightEnter else {
            armedSince = nil
            return .none
        }
        if armedSince == nil { armedSince = now }
        guard let armed = armedSince, now - armed >= configuration.minPrepDwell else {
            return .none
        }
        prepConfirmedTime = armed
        return enter(.prep, at: now)
    }

    private mutating func stepPrep(now: TimeInterval, height: Double?, speed: Double) -> SwingDetectorOutput {
        // Racquet dropped back down without swinging — disarm.
        if let height, height < configuration.prepHeightEnter * 0.5, speed < configuration.downswingSpeedEnter {
            return abortToIdle(at: now)
        }
        if speed >= configuration.downswingSpeedEnter {
            downswingStart = now
            peakSpeed = speed
            peakSpeedTime = now
            return enter(.downswing, at: now)
        }
        return .none
    }

    private mutating func stepDownswing(now: TimeInterval, speed: Double) -> SwingDetectorOutput {
        if speed > peakSpeed {
            peakSpeed = speed
            peakSpeedTime = now
        }
        guard peakSpeed >= configuration.contactMinPeakSpeed else { return .none }
        if speed <= peakSpeed * configuration.contactDropRatio {
            contactTime = peakSpeedTime ?? now
            return enter(.contact, at: now)
        }
        return .none
    }

    private mutating func stepFollowThrough(now: TimeInterval, speed: Double) -> SwingDetectorOutput {
        if speed < configuration.followThroughEndSpeed {
            if followThroughSettledSince == nil { followThroughSettledSince = now }
            if let settled = followThroughSettledSince,
               now - settled >= configuration.followThroughDwell {
                return completeSwing(endTime: now)
            }
        } else {
            followThroughSettledSince = nil
        }
        return .none
    }

    // MARK: - Transitions

    private mutating func enter(_ next: SwingPhase, at time: TimeInterval) -> SwingDetectorOutput {
        phase = next
        phaseEnteredTime = time
        if next == .followThrough { followThroughSettledSince = nil }
        return .phaseChanged(next)
    }

    private mutating func completeSwing(endTime: TimeInterval) -> SwingDetectorOutput {
        let start = downswingStart ?? prepConfirmedTime ?? endTime
        var times: [SwingPhase: TimeInterval] = [:]
        times[.prep] = prepConfirmedTime
        times[.downswing] = downswingStart
        times[.contact] = contactTime
        times[.followThrough] = endTime
        let range = (start - configuration.prePadding)...(endTime + configuration.postPadding)
        let window = SwingObservationWindow(phaseTimes: times, timeRange: range)
        phase = .idle
        lastSwingEndTime = endTime
        clearSwingState()
        return .swingCompleted(window)
    }

    private mutating func abortToIdle(at time: TimeInterval) -> SwingDetectorOutput {
        let wasMidSwing = phase != .idle
        phase = .idle
        clearSwingState()
        return wasMidSwing ? .phaseChanged(.idle) : .none
    }

    private mutating func clearSwingState() {
        armedSince = nil
        prepConfirmedTime = nil
        downswingStart = nil
        peakSpeed = 0
        peakSpeedTime = nil
        contactTime = nil
        followThroughSettledSince = nil
        phaseEnteredTime = nil
        unreliableSince = nil
    }

    // MARK: - Geometry

    /// Wrist height above the hip line in torso units (positive = wrist above hips).
    /// In screen space +y points down, so a higher physical position is a smaller y.
    private func wristHeightAboveHips(_ frame: PoseFrame) -> Double? {
        guard let wrist = frame.point(handedness.racquetWrist),
              let hips = frame.hipCenter,
              let torso = frame.torsoLength else { return nil }
        return (hips.y - wrist.y) / torso
    }
}
