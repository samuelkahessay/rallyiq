import Foundation

// MARK: - Planar geometry

/// Minimal 2D vector used throughout the pure Swing Studio domain logic so the
/// detector, metrics, and pitch math stay free of any framework import and remain
/// trivially unit-testable.
struct PlanarVector: Sendable, Codable, Equatable {
    var x: Double
    var y: Double

    static let zero = PlanarVector(x: 0, y: 0)

    init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    var length: Double { (x * x + y * y).squareRoot() }

    func dot(_ other: PlanarVector) -> Double { x * other.x + y * other.y }

    static func - (lhs: PlanarVector, rhs: PlanarVector) -> PlanarVector {
        PlanarVector(x: lhs.x - rhs.x, y: lhs.y - rhs.y)
    }

    static func + (lhs: PlanarVector, rhs: PlanarVector) -> PlanarVector {
        PlanarVector(x: lhs.x + rhs.x, y: lhs.y + rhs.y)
    }

    static func * (lhs: PlanarVector, rhs: Double) -> PlanarVector {
        PlanarVector(x: lhs.x * rhs, y: lhs.y * rhs)
    }

    func normalized() -> PlanarVector {
        let len = length
        guard len > 1e-9 else { return .zero }
        return PlanarVector(x: x / len, y: y / len)
    }

    /// Rotates the vector by `radians` counter-clockwise in screen space.
    func rotated(by radians: Double) -> PlanarVector {
        let c = cos(radians)
        let s = sin(radians)
        return PlanarVector(x: x * c - y * s, y: x * s + y * c)
    }

    /// Midpoint between two vectors.
    static func midpoint(_ a: PlanarVector, _ b: PlanarVector) -> PlanarVector {
        PlanarVector(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
    }
}

/// Interior angle (degrees) at `vertex` formed by the rays to `a` and `b`.
func interiorAngleDegrees(vertex: PlanarVector, a: PlanarVector, b: PlanarVector) -> Double {
    let u = (a - vertex)
    let v = (b - vertex)
    let denom = u.length * v.length
    guard denom > 1e-9 else { return 0 }
    let cosine = max(-1, min(1, u.dot(v) / denom))
    return acos(cosine) * 180 / .pi
}

// MARK: - Pose

/// One detected joint in normalized image coordinates (origin top-left, +y down,
/// 0...1 on each axis), matching the convention used by `LiveOverlayProjection`.
struct JointPoint: Sendable, Codable, Equatable {
    var x: Double
    var y: Double
    var confidence: Double

    init(x: Double, y: Double, confidence: Double) {
        self.x = x
        self.y = y
        self.confidence = confidence
    }

    var location: PlanarVector { PlanarVector(x: x, y: y) }
}

enum SwingBodyJoint: String, Codable, CaseIterable, Sendable {
    case nose, neck
    case leftShoulder, rightShoulder
    case leftElbow, rightElbow
    case leftWrist, rightWrist
    case leftHip, rightHip
    case leftKnee, rightKnee
    case leftAnkle, rightAnkle
    case root
}

/// Subset of the 21-joint hand pose persisted for racquet-line and wrist-cock math.
struct HandPoseSnapshot: Sendable, Codable, Equatable {
    var wrist: JointPoint
    var indexMCP: JointPoint
    var middleMCP: JointPoint
    var littleMCP: JointPoint
}

enum PlayerHandedness: String, Codable, Sendable, CaseIterable {
    case right
    case left

    /// The wrist that holds the racquet for this handedness.
    var racquetWrist: SwingBodyJoint { self == .right ? .rightWrist : .leftWrist }
    var racquetElbow: SwingBodyJoint { self == .right ? .rightElbow : .leftElbow }
    var racquetShoulder: SwingBodyJoint { self == .right ? .rightShoulder : .leftShoulder }
}

/// A glanceable coaching symbol for the live overlay. The cue is spoken aloud, so the screen only
/// needs the direction: one SF Symbol + a one-word label + the skeleton region to highlight. Driven
/// by the coach's controlled `focusArea` vocabulary, so it stays deterministic across both the LLM
/// and template coaches.
struct CoachingCueSymbol: Equatable {
    enum Region: Equatable {
        case wrist
        case shoulder
        case root
    }

    /// Whether the cue corrects (yellow arrow) or reinforces good form (green check).
    enum Tone: Equatable {
        case correct
        case reinforce
    }

    var systemImage: String
    var label: String
    var region: Region
    var tone: Tone
}

enum CoachingCueSymbolMap {
    /// The overlay symbol for a cue. `isReinforcing` (from the driving metric's z-score sign)
    /// swaps the corrective arrow for a green "GOOD" check when the coach is praising rather than
    /// correcting — so a "strong follow-through" cue never shows an "extend more" arrow.
    ///
    /// Directional cues (the follow-through "extend" arrow) point toward the player's hitting side,
    /// so they must be resolved for `handedness` — a left-hander's follow-through extends to the
    /// opposite side of the screen. A front-camera preview is horizontally mirrored, which flips the
    /// on-screen side once more; the final horizontal direction is therefore `handedness` XOR
    /// `isPreviewMirrored`.
    static func symbol(
        forFocusArea focusArea: String?,
        isReinforcing: Bool,
        handedness: PlayerHandedness = .right,
        isPreviewMirrored: Bool = false
    ) -> CoachingCueSymbol? {
        // A racquet-side arrow points screen-right for a right-hander shown un-mirrored. Flip it for
        // a left-hander, and flip once more when the preview is mirrored (front camera).
        let pointsLeft = (handedness == .left) != isPreviewMirrored
        guard let corrective = correctiveSymbol(forFocusArea: focusArea, pointsLeft: pointsLeft) else { return nil }
        guard isReinforcing else { return corrective }
        // Same body region, but a green "you nailed it" check instead of a corrective arrow.
        return CoachingCueSymbol(
            systemImage: "checkmark.circle.fill",
            label: "GOOD",
            region: corrective.region,
            tone: .reinforce
        )
    }

    private static func correctiveSymbol(forFocusArea focusArea: String?, pointsLeft: Bool) -> CoachingCueSymbol? {
        switch focusArea {
        case "prep":
            return CoachingCueSymbol(systemImage: "arrow.up", label: "PREP", region: .shoulder, tone: .correct)
        case "swing-path":
            return CoachingCueSymbol(systemImage: "wind", label: "SMOOTH", region: .wrist, tone: .correct)
        case "contact":
            return CoachingCueSymbol(systemImage: "bolt.fill", label: "SNAP", region: .wrist, tone: .correct)
        case "follow-through":
            // The only directional cue: extend up-and-out toward the hitting side.
            let arrow = pointsLeft ? "arrow.up.left" : "arrow.up.right"
            return CoachingCueSymbol(systemImage: arrow, label: "EXTEND", region: .wrist, tone: .correct)
        case "footwork", "movement":
            return CoachingCueSymbol(systemImage: "figure.run", label: "MOVE", region: .root, tone: .correct)
        default:
            return nil
        }
    }
}

/// A single inferred body pose at a known time on the recording timeline
/// (`time` = frame presentation time − first frame presentation time).
struct PoseFrame: Sendable, Equatable {
    var time: TimeInterval
    var joints: [SwingBodyJoint: JointPoint]
    var hand: HandPoseSnapshot?
    /// Inferred racquet-shaft direction (normalized image space, wrist → head), smoothed by the
    /// analysis engine. `nil` when no reliable direction is available (the renderer then falls
    /// back to a per-frame hand/forearm estimate). Optional + `decodeIfPresent` keeps older
    /// saved sessions, which predate this field, decodable.
    var racquetDirection: PlanarVector?

    init(
        time: TimeInterval,
        joints: [SwingBodyJoint: JointPoint],
        hand: HandPoseSnapshot? = nil,
        racquetDirection: PlanarVector? = nil
    ) {
        self.time = time
        self.joints = joints
        self.hand = hand
        self.racquetDirection = racquetDirection
    }

    /// Reliable location of a joint, or nil when missing or below the confidence floor.
    func point(_ joint: SwingBodyJoint, minimumConfidence: Double = 0.1) -> PlanarVector? {
        guard let j = joints[joint], j.confidence >= minimumConfidence else { return nil }
        return j.location
    }

    /// Mid-hip ("root") location, falling back to the average of the two hips.
    var hipCenter: PlanarVector? {
        if let root = point(.root) { return root }
        guard let l = point(.leftHip), let r = point(.rightHip) else { return nil }
        return .midpoint(l, r)
    }

    var shoulderCenter: PlanarVector? {
        if let neck = point(.neck) { return neck }
        guard let l = point(.leftShoulder), let r = point(.rightShoulder) else { return nil }
        return .midpoint(l, r)
    }

    /// Distance neck→mid-hip; the unit by which Swing Studio normalizes all lengths so
    /// metrics are largely invariant to the player's distance from the camera.
    var torsoLength: Double? {
        guard let shoulders = shoulderCenter, let hips = hipCenter else { return nil }
        let len = (shoulders - hips).length
        return len > 1e-4 ? len : nil
    }

    /// True when both the shoulder line and the hip line are resolved — the minimum for a
    /// trustworthy full-body pose. The live overlay and coaching gate on this so a partial body
    /// (e.g. an arm filling the frame as the player reaches for the phone) never draws a confident
    /// skeleton or pins a coaching cue. See `LiveVisionEngine.poseOverlayUpdate`.
    var isFullBodyVisible: Bool { shoulderCenter != nil && hipCenter != nil }
}

// Joints persist through a `[String: JointPoint]` keyed by raw value so the on-disk
// JSON stays human-readable instead of Swift's default array-of-pairs encoding.
extension PoseFrame: Codable {
    private enum CodingKeys: String, CodingKey { case time, joints, hand, racquetDirection }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        time = try container.decode(TimeInterval.self, forKey: .time)
        hand = try container.decodeIfPresent(HandPoseSnapshot.self, forKey: .hand)
        racquetDirection = try container.decodeIfPresent(PlanarVector.self, forKey: .racquetDirection)
        let raw = try container.decode([String: JointPoint].self, forKey: .joints)
        var mapped: [SwingBodyJoint: JointPoint] = [:]
        for (key, value) in raw {
            if let joint = SwingBodyJoint(rawValue: key) { mapped[joint] = value }
        }
        joints = mapped
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(time, forKey: .time)
        try container.encodeIfPresent(hand, forKey: .hand)
        try container.encodeIfPresent(racquetDirection, forKey: .racquetDirection)
        let raw = Dictionary(uniqueKeysWithValues: joints.map { ($0.key.rawValue, $0.value) })
        try container.encode(raw, forKey: .joints)
    }
}

// MARK: - Swing phases & metrics

enum SwingPhase: String, Codable, Sendable, CaseIterable {
    case idle
    case prep
    case downswing
    case contact
    case followThrough
}

enum SwingShotType: String, Codable, Sendable {
    case forehand
    case backhand
    case unknown
}

/// Estimated racquet/ball contact location relative to the player's mid-hip, in
/// torso-length units. Positive `lateralOffset` is toward the racquet side.
struct ContactPointEstimate: Sendable, Codable, Equatable {
    var lateralOffset: Double
    var height: Double
}

/// Squash-specific swing measurements, all derived from a windowed pose sequence.
/// Optional fields are nil when their supporting joints (hand, knees) were unreliable.
struct SwingMetrics: Sendable, Codable, Equatable {
    var prepHeight: Double            // wrist height above hips at downswing start (torso units)
    var prepEarliness: Double         // seconds the racquet was set before the downswing
    var elbowPrepAngle: Double        // shoulder–elbow–wrist angle at prep (degrees)
    var wristCockAngle: Double?       // forearm vs hand angle at prep (degrees), hand pose only
    var shoulderRotationProxy: Double // |shoulder-line rotation| prep→contact (degrees)
    var swingPlaneFlatness: Double    // RMS off-line residual of the downswing path (torso units)
    var pathSmoothness: Double        // 0...1, 1 = smoothest (low normalized jerk)
    var followThroughExtension: Double// max wrist reach from shoulder during follow-through (torso units)
    var lungeDepth: Double?           // hip vertical drop prep→contact (torso units)
    var contactPoint: ContactPointEstimate?
    var peakWristSpeed: Double        // peak wrist speed in the downswing (torso units / second)
}

/// A completed, measured swing on the recording timeline.
struct SwingEvent: Sendable, Codable, Identifiable, Equatable {
    var id: UUID
    var index: Int
    var phaseTimes: [SwingPhase: TimeInterval]
    var timeRange: ClosedRange<TimeInterval>
    var shotType: SwingShotType
    var metrics: SwingMetrics

    init(
        id: UUID = UUID(),
        index: Int,
        phaseTimes: [SwingPhase: TimeInterval],
        timeRange: ClosedRange<TimeInterval>,
        shotType: SwingShotType,
        metrics: SwingMetrics
    ) {
        self.id = id
        self.index = index
        self.phaseTimes = phaseTimes
        self.timeRange = timeRange
        self.shotType = shotType
        self.metrics = metrics
    }

    var contactTime: TimeInterval { phaseTimes[.contact] ?? timeRange.lowerBound }
}

extension SwingEvent {
    private enum CodingKeys: String, CodingKey {
        case id, index, phaseTimes, timeRangeStart, timeRangeEnd, shotType, metrics
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        index = try c.decode(Int.self, forKey: .index)
        let rawTimes = try c.decode([String: TimeInterval].self, forKey: .phaseTimes)
        phaseTimes = Dictionary(uniqueKeysWithValues: rawTimes.compactMap { key, value in
            SwingPhase(rawValue: key).map { ($0, value) }
        })
        let start = try c.decode(TimeInterval.self, forKey: .timeRangeStart)
        let end = try c.decode(TimeInterval.self, forKey: .timeRangeEnd)
        timeRange = start...max(start, end)
        shotType = try c.decode(SwingShotType.self, forKey: .shotType)
        metrics = try c.decode(SwingMetrics.self, forKey: .metrics)
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(index, forKey: .index)
        let rawTimes = Dictionary(uniqueKeysWithValues: phaseTimes.map { ($0.key.rawValue, $0.value) })
        try c.encode(rawTimes, forKey: .phaseTimes)
        try c.encode(timeRange.lowerBound, forKey: .timeRangeStart)
        try c.encode(timeRange.upperBound, forKey: .timeRangeEnd)
        try c.encode(shotType, forKey: .shotType)
        try c.encode(metrics, forKey: .metrics)
    }
}

// MARK: - Persisted records

/// A swing plus the decimated pose frames needed to redraw its replay overlay.
struct SwingRecord: Sendable, Codable, Equatable, Identifiable {
    var event: SwingEvent
    var poses: [PoseFrame]

    var id: UUID { event.id }
}

enum CameraMountPitch: String, Codable, Sendable {
    case angledUp
    case level
    case angledDown

    var displayName: String {
        switch self {
        case .angledUp: return "Angled up"
        case .level: return "Level"
        case .angledDown: return "Angled down"
        }
    }
}

/// Manifest entry for one Swing Studio practice session.
struct SwingPracticeSession: Codable, Identifiable, Equatable, Sendable {
    static let currentSchemaVersion = 1

    var id: UUID
    var createdAt: Date
    var durationSeconds: Double?
    var videoRelativePath: String
    var swingsRelativePath: String
    var swingCount: Int
    var mountPitch: CameraMountPitch
    var handedness: PlayerHandedness
    var summaryText: String?
    var schemaVersion: Int

    init(
        id: UUID = UUID(),
        createdAt: Date = Date(),
        durationSeconds: Double? = nil,
        videoRelativePath: String,
        swingsRelativePath: String,
        swingCount: Int,
        mountPitch: CameraMountPitch,
        handedness: PlayerHandedness,
        summaryText: String? = nil,
        schemaVersion: Int = SwingPracticeSession.currentSchemaVersion
    ) {
        self.id = id
        self.createdAt = createdAt
        self.durationSeconds = durationSeconds
        self.videoRelativePath = videoRelativePath
        self.swingsRelativePath = swingsRelativePath
        self.swingCount = swingCount
        self.mountPitch = mountPitch
        self.handedness = handedness
        self.summaryText = summaryText
        self.schemaVersion = schemaVersion
    }
}

// MARK: - Racquet overlay geometry

/// Infers the racquet-shaft direction (normalized image space, pointing wrist → racquet head)
/// from the racquet-hand pose, falling back to the forearm when the hand is missing or its
/// knuckle row is too collapsed to trust. Pure and framework-free so it stays unit-testable and
/// is shared by the live engine and the replay renderer.
enum SwingRacquetGeometry {
    /// Weight floor on the hand axis even at zero confidence, so a detected-but-noisy hand still
    /// leads over the forearm rather than being overridden by it.
    private static let handWeightFloor = 0.6
    /// Knuckle-row span (index↔little, normalized units) at which the hand is fully trusted.
    private static let fullSpan = 0.04

    /// - Returns: the shaft direction (a unit vector) and a 0…1 confidence. When the hand is
    ///   absent the forearm direction is returned with confidence 0.
    static func shaftDirection(
        hand: HandPoseSnapshot?,
        wrist: PlanarVector,
        elbow: PlanarVector
    ) -> (direction: PlanarVector, confidence: Double) {
        let forearm = (wrist - elbow).normalized()
        guard let hand else { return (forearm, 0) }

        // Hand long axis: wrist → midpoint of the knuckle row. The midpoint of the two
        // widely-separated knuckles is steadier than any single MCP and is already oriented out
        // of the hand toward the racquet head — so no sign flip is applied (that would erase a
        // legitimately cocked or back-pointing shaft).
        let knuckleMid = PlanarVector.midpoint(hand.indexMCP.location, hand.littleMCP.location)
        let axis = knuckleMid - hand.wrist.location
        let axisLength = axis.length
        guard axisLength > 1e-4 else { return (forearm, 0) }
        let handDir = axis * (1 / axisLength)

        // Confidence from joint reliability and knuckle-row separation (which collapses when the
        // hand is edge-on to the camera).
        let span = (hand.indexMCP.location - hand.littleMCP.location).length
        let jointConfidence = min(hand.wrist.confidence, min(hand.indexMCP.confidence, hand.littleMCP.confidence))
        let confidence = max(0, min(1, jointConfidence * min(1, span / fullSpan)))

        // Confidence-gated blend toward the forearm only damps noise; a confident hand is never
        // pulled back past the forearm.
        let handWeight = handWeightFloor + (1 - handWeightFloor) * confidence
        let blended = handDir * handWeight + forearm * (1 - handWeight)
        let blendedLength = blended.length
        let direction = blendedLength > 1e-6 ? blended * (1 / blendedLength) : handDir
        return (direction, confidence)
    }
}

/// Temporally smooths the inferred racquet-shaft direction and bridges brief hand-detection
/// dropouts, working on the recording timeline (`frame.time`) so live capture and replay behave
/// identically. Pure value type; the engine actor owns the single mutable instance.
struct RacquetDirectionSmoother {
    /// EMA weight applied to the per-frame angle delta.
    var smoothing = 0.35
    /// How long (seconds on the recording timeline) a last-good direction is reused when no fresh
    /// detection arrives, before the overlay falls back.
    var holdWindow: TimeInterval = 0.25
    /// Angle steps at or beyond this (radians) bypass the EMA and snap — the racquet really does
    /// swing fast through contact.
    var snapThreshold = Double.pi / 2
    /// Confidence at or above which a measurement is treated as a fresh sample.
    var confidenceFloor = 0.15

    private var angle: Double?
    private var lastSampleTime: TimeInterval?

    /// Feeds a fresh measurement (or `nil` when none this frame) and returns the direction to
    /// display, or `nil` when there is no valid direction within the hold window.
    mutating func update(direction: PlanarVector?, confidence: Double, time: TimeInterval) -> PlanarVector? {
        if let direction, direction.length > 1e-6, confidence >= confidenceFloor {
            let sample = atan2(direction.y, direction.x)
            if let previous = angle {
                // Smooth the angle (not the raw vector — averaging vectors cancels near ±π).
                var delta = sample - previous
                while delta > Double.pi { delta -= 2 * Double.pi }
                while delta <= -Double.pi { delta += 2 * Double.pi }
                angle = abs(delta) >= snapThreshold ? sample : previous + smoothing * delta
            } else {
                angle = sample
            }
            lastSampleTime = time
            return unitVector(angle!)
        }
        if let angle, let lastSampleTime, time - lastSampleTime <= holdWindow {
            return unitVector(angle)
        }
        return nil
    }

    mutating func reset() {
        angle = nil
        lastSampleTime = nil
    }

    private func unitVector(_ radians: Double) -> PlanarVector {
        PlanarVector(x: cos(radians), y: sin(radians))
    }
}
