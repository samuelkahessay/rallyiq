import Foundation

/// A time-bounded ring buffer of `PoseFrame`s with the kinematics queries the swing
/// detector and metrics calculator need. Pure value type — no framework imports — so
/// it can be driven with synthetic pose sequences in unit tests.
struct PoseHistoryBuffer: Sendable {
    private(set) var frames: [PoseFrame] = []

    /// Frames older than `retention` seconds behind the newest frame are dropped.
    var retention: TimeInterval

    init(retention: TimeInterval = 6.0) {
        self.retention = retention
    }

    var latest: PoseFrame? { frames.last }

    mutating func append(_ frame: PoseFrame) {
        frames.append(frame)
        let cutoff = frame.time - retention
        if frames.first.map({ $0.time < cutoff }) == true {
            frames.removeAll { $0.time < cutoff }
        }
    }

    mutating func reset() { frames.removeAll(keepingCapacity: true) }

    func frames(in range: ClosedRange<TimeInterval>) -> [PoseFrame] {
        frames.filter { range.contains($0.time) }
    }

    /// Most recent frame at or before `time`.
    func frame(atOrBefore time: TimeInterval) -> PoseFrame? {
        frames.last { $0.time <= time + 1e-6 }
    }

    /// Reliable location of `joint` at the frame at-or-before `time`.
    func location(of joint: SwingBodyJoint, atOrBefore time: TimeInterval) -> PlanarVector? {
        frame(atOrBefore: time)?.point(joint)
    }

    /// Average velocity (image units / second) of `joint` over the trailing `window`,
    /// measured back from the frame at-or-before `time`. Nil if either end is unreliable.
    func velocity(
        of joint: SwingBodyJoint,
        at time: TimeInterval,
        window: TimeInterval
    ) -> PlanarVector? {
        guard let recent = frame(atOrBefore: time),
              let recentPoint = recent.point(joint) else { return nil }
        guard let earlier = frame(atOrBefore: recent.time - window),
              let earlierPoint = earlier.point(joint) else { return nil }
        let dt = recent.time - earlier.time
        guard dt > 1e-4 else { return nil }
        let delta = recentPoint - earlierPoint
        return delta * (1.0 / dt)
    }

    /// Wrist speed in torso-length units per second at `time`, using the torso length
    /// of the sampled frame so the result is invariant to camera distance.
    ///
    /// `torsoBand` is a plausibility gate on the divisor: a collapsed close-up torso (the player
    /// reaching for the phone, a partial body filling the frame) is a tiny denominator that
    /// amplifies pixel jitter into a huge "speed" and fabricates contact peaks. Frames whose torso
    /// falls outside the band return `nil` so the caller can hold rather than trust the value.
    func normalizedSpeed(
        of joint: SwingBodyJoint,
        at time: TimeInterval,
        window: TimeInterval,
        torsoBand: ClosedRange<Double> = 1e-5...(.greatestFiniteMagnitude)
    ) -> Double? {
        guard let velocity = velocity(of: joint, at: time, window: window) else { return nil }
        guard let torso = frame(atOrBefore: time)?.torsoLength, torsoBand.contains(torso) else { return nil }
        return velocity.length / torso
    }
}
