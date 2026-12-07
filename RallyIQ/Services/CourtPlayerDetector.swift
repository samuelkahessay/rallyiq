import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Vision

struct CaptureFrameClock: Sendable {
    private var firstPresentationTime: CMTime?
    private var firstFallbackTime: TimeInterval?
    private var lastPresentationRelativeTime: TimeInterval = 0

    mutating func relativeTime(for presentationTime: CMTime, fallback: TimeInterval) -> TimeInterval {
        let seconds = CMTimeGetSeconds(presentationTime)
        guard seconds.isFinite else {
            return relativeFallbackTime(fallback)
        }
        if firstPresentationTime == nil {
            firstPresentationTime = presentationTime
        }
        guard let firstPresentationTime else {
            return 0
        }
        let relativeSeconds = CMTimeGetSeconds(presentationTime - firstPresentationTime)
        lastPresentationRelativeTime = relativeSeconds.isFinite ? max(0, relativeSeconds) : 0
        return lastPresentationRelativeTime
    }

    private mutating func relativeFallbackTime(_ fallback: TimeInterval) -> TimeInterval {
        guard firstPresentationTime == nil else {
            return lastPresentationRelativeTime
        }
        guard fallback.isFinite else {
            return 0
        }
        if firstFallbackTime == nil {
            firstFallbackTime = fallback
        }
        guard let firstFallbackTime else {
            return 0
        }
        let relativeSeconds = fallback - firstFallbackTime
        return relativeSeconds.isFinite ? max(0, relativeSeconds) : 0
    }
}

struct CourtPlayerDetection: Identifiable, Equatable, Sendable {
    var id: String
    var label: String
    var pixelRect: CGRect
    var footpoint: CourtPoint
    var confidence: Double
    /// Clothing-colour signature sampled from this Player's shirt and upper legs; nil when the
    /// frame could not be sampled. Lets the tracker tell the Players apart where position is ambiguous.
    var appearance: PlayerAppearanceSignature?
}

/// Chooses two player start-positions from raw detections so live capture can auto-seed a
/// calibration draft without the user tapping. Leftmost confident detection becomes player1,
/// rightmost becomes player2 — matching the detector's own left-to-right labelling convention.
enum PlayerStartSeed {
    static func seed(
        from detections: [CourtPlayerDetection],
        minimumConfidence: Double
    ) -> (player1: CourtPoint, player2: CourtPoint)? {
        let confident = detections.filter { $0.confidence >= minimumConfidence }
        guard confident.count >= 2 else { return nil }
        // Keep the two strongest detections, then order those two by foot x so player1 is always
        // the court-left start and player2 the court-right — the same convention the detector uses.
        let ordered = confident
            .sorted { $0.confidence > $1.confidence }
            .prefix(2)
            .sorted { $0.footpoint.x < $1.footpoint.x }
        return (player1: ordered[0].footpoint, player2: ordered[1].footpoint)
    }
}

protocol CourtPlayerDetecting: Sendable {
    func detect(in frame: CameraFrame, sourceSize: CGSize) async -> [CourtPlayerDetection]
}

struct CourtPlayerPose: Equatable, Sendable {
    var joints: [SwingBodyJoint: JointPoint]
}

enum CourtPlayerPoseMapper {
    private static let minimumJointConfidence = 0.15

    /// `appearance` is called once, with the poses that survive the confidence cut in court-left to
    /// court-right order, and returns one signature per pose (nil where it could not be sampled).
    /// Pixel access stays with the caller, so this mapping stays pure.
    static func detections(
        from poses: [CourtPlayerPose],
        sourceSize: CGSize,
        limit: Int = 2,
        appearance: ([CourtPlayerPose]) -> [PlayerAppearanceSignature?] = { _ in [] }
    ) -> [CourtPlayerDetection] {
        let ordered = poses.compactMap { pose in
            detection(from: pose, sourceSize: sourceSize).map { (pose: pose, detection: $0) }
        }
            // Keep the `limit` most confident detections first, so a leftmost low-confidence
            // bystander (or someone on the adjacent court seen through the side glass) can't evict a
            // real player — matching PlayerStartSeed.seed.
            .sorted { $0.detection.confidence > $1.detection.confidence }
            .prefix(limit)
            // Then order the survivors court-left → court-right for stable P1/P2 labelling.
            .sorted { left, right in
                if abs(left.detection.footpoint.x - right.detection.footpoint.x) > 0.001 {
                    return left.detection.footpoint.x < right.detection.footpoint.x
                }
                return left.detection.confidence > right.detection.confidence
            }
        let signatures = ordered.isEmpty ? [] : appearance(ordered.map(\.pose))
        return ordered.enumerated().map { index, entry in
            CourtPlayerDetection(
                id: "pose-\(index)",
                label: "P\(index + 1)",
                pixelRect: entry.detection.pixelRect,
                footpoint: entry.detection.footpoint,
                confidence: entry.detection.confidence,
                appearance: index < signatures.count ? signatures[index] : nil
            )
        }
    }

    private static func detection(from pose: CourtPlayerPose, sourceSize: CGSize) -> CourtPlayerDetection? {
        let visibleJoints = pose.joints.values.filter { $0.confidence >= minimumJointConfidence }
        guard !visibleJoints.isEmpty else { return nil }

        let minX = clamp(visibleJoints.map(\.x).min() ?? 0)
        let maxX = clamp(visibleJoints.map(\.x).max() ?? minX)
        let minY = clamp(visibleJoints.map(\.y).min() ?? 0)
        let maxY = clamp(visibleJoints.map(\.y).max() ?? minY)
        let rect = normalizedRect(
            minX: minX,
            minY: minY,
            maxX: max(maxX, minX),
            maxY: max(maxY, minY),
            sourceSize: sourceSize
        )
        let footpoint = footpoint(for: pose, fallbackRect: rect, sourceSize: sourceSize)
        let confidence = visibleJoints.map(\.confidence).reduce(0, +) / Double(visibleJoints.count)

        return CourtPlayerDetection(
            id: "pose",
            label: "P",
            pixelRect: rect,
            footpoint: footpoint,
            confidence: confidence
        )
    }

    private static func normalizedRect(
        minX: Double,
        minY: Double,
        maxX: Double,
        maxY: Double,
        sourceSize: CGSize
    ) -> CGRect {
        let width = max(CGFloat(maxX - minX) * sourceSize.width, 1)
        let height = max(CGFloat(maxY - minY) * sourceSize.height, 1)
        return CGRect(
            x: CGFloat(minX) * sourceSize.width,
            y: CGFloat(minY) * sourceSize.height,
            width: width,
            height: height
        )
    }

    private static func footpoint(
        for pose: CourtPlayerPose,
        fallbackRect: CGRect,
        sourceSize: CGSize
    ) -> CourtPoint {
        let width = Double(sourceSize.width)
        let height = Double(sourceSize.height)
        let left = confidentJoint(.leftAnkle, in: pose)
        let right = confidentJoint(.rightAnkle, in: pose)

        // Ankles sit on the floor, so any visible ankle is the best footpoint.
        // Prefer the midpoint of both feet, but fall back to a single visible ankle
        // when the other foot is occluded — a common case that must not collapse to
        // the bounding-box bottom (knee/hip level).
        switch (left, right) {
        case let (left?, right?):
            return CourtPoint(x: (left.x + right.x) * 0.5 * width, y: (left.y + right.y) * 0.5 * height)
        case let (left?, nil):
            return CourtPoint(x: left.x * width, y: left.y * height)
        case let (nil, right?):
            return CourtPoint(x: right.x * width, y: right.y * height)
        case (nil, nil):
            break
        }

        // No ankle is visible. If a hip+knee pair is, extrapolate the ankle one shin
        // below the knee (shin ≈ thigh) so the footpoint projects toward the floor
        // rather than staying at knee/hip level, which would place the player too
        // far up-court.
        if let ankle = extrapolatedAnkle(from: pose) {
            return CourtPoint(x: ankle.x * width, y: ankle.y * height)
        }

        return CourtPoint(x: fallbackRect.midX, y: fallbackRect.maxY)
    }

    /// Estimates the ankle position from visible hip+knee pairs by mirroring the
    /// thigh vector below the knee. Returns nil when no side has both a hip and a
    /// knee visible.
    private static func extrapolatedAnkle(from pose: CourtPlayerPose) -> JointPoint? {
        let sides: [(hip: SwingBodyJoint, knee: SwingBodyJoint)] = [
            (.leftHip, .leftKnee),
            (.rightHip, .rightKnee)
        ]
        var xs: [Double] = []
        var ys: [Double] = []
        for side in sides {
            guard let hip = confidentJoint(side.hip, in: pose),
                  let knee = confidentJoint(side.knee, in: pose) else { continue }
            xs.append(clamp(knee.x + (knee.x - hip.x)))
            ys.append(clamp(knee.y + (knee.y - hip.y)))
        }
        guard !xs.isEmpty else { return nil }
        return JointPoint(
            x: xs.reduce(0, +) / Double(xs.count),
            y: ys.reduce(0, +) / Double(ys.count),
            confidence: 1
        )
    }

    private static func confidentJoint(_ joint: SwingBodyJoint, in pose: CourtPlayerPose) -> JointPoint? {
        guard let point = pose.joints[joint], point.confidence >= minimumJointConfidence else {
            return nil
        }
        return point
    }

    private static func clamp(_ value: Double) -> Double {
        min(max(value, 0), 1)
    }
}

struct VisionCourtPlayerDetector: CourtPlayerDetecting {
    private static let bodyJointMap: [SwingBodyJoint: HumanBodyPoseObservation.JointName] = [
        .nose: .nose, .neck: .neck,
        .leftShoulder: .leftShoulder, .rightShoulder: .rightShoulder,
        .leftElbow: .leftElbow, .rightElbow: .rightElbow,
        .leftWrist: .leftWrist, .rightWrist: .rightWrist,
        .leftHip: .leftHip, .rightHip: .rightHip,
        .leftKnee: .leftKnee, .rightKnee: .rightKnee,
        .leftAnkle: .leftAnkle, .rightAnkle: .rightAnkle,
        .root: .root
    ]
    private static let legacyBodyJointMap: [SwingBodyJoint: VNHumanBodyPoseObservation.JointName] = [
        .nose: .nose, .neck: .neck,
        .leftShoulder: .leftShoulder, .rightShoulder: .rightShoulder,
        .leftElbow: .leftElbow, .rightElbow: .rightElbow,
        .leftWrist: .leftWrist, .rightWrist: .rightWrist,
        .leftHip: .leftHip, .rightHip: .rightHip,
        .leftKnee: .leftKnee, .rightKnee: .rightKnee,
        .leftAnkle: .leftAnkle, .rightAnkle: .rightAnkle,
        .root: .root
    ]

    func detect(in frame: CameraFrame, sourceSize: CGSize) async -> [CourtPlayerDetection] {
        do {
            let request = DetectHumanBodyPoseRequest()
            let observations = try await request.perform(on: frame.pixelBuffer, orientation: frame.orientation)
            let poses = observations.compactMap(Self.pose(from:))
            // A successful modern request is authoritative even when it finds nobody — an empty
            // court is the common case, and re-running the legacy request would double the pose
            // inference cost on every empty tick. Legacy is an error fallback only.
            return Self.detections(from: poses, in: frame, sourceSize: sourceSize)
        } catch {
            return legacyDetect(in: frame, sourceSize: sourceSize)
        }
    }

    /// Not private: the identity replay test feeds it poses cached on a Mac, because the iOS
    /// Simulator cannot run the body-pose request.
    static func detections(
        from poses: [CourtPlayerPose],
        in frame: CameraFrame,
        sourceSize: CGSize
    ) -> [CourtPlayerDetection] {
        CourtPlayerPoseMapper.detections(from: poses, sourceSize: sourceSize) { survivors in
            PlayerAppearanceExtractor.signatures(for: survivors, in: frame.pixelBuffer)
        }
    }

    private static func pose(from observation: HumanBodyPoseObservation) -> CourtPlayerPose? {
        var joints: [SwingBodyJoint: JointPoint] = [:]
        for (joint, name) in bodyJointMap {
            if let detected = observation.joint(for: name) {
                joints[joint] = jointPoint(from: detected)
            }
        }
        return joints.isEmpty ? nil : CourtPlayerPose(joints: joints)
    }

    private func legacyDetect(in frame: CameraFrame, sourceSize: CGSize) -> [CourtPlayerDetection] {
        let request = VNDetectHumanBodyPoseRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: frame.pixelBuffer, orientation: frame.orientation, options: [:])
        do {
            try handler.perform([request])
            let poses = (request.results ?? []).compactMap(Self.legacyPose(from:))
            return Self.detections(from: poses, in: frame, sourceSize: sourceSize)
        } catch {
            return []
        }
    }

    private static func legacyPose(from observation: VNHumanBodyPoseObservation) -> CourtPlayerPose? {
        guard let recognizedPoints = try? observation.recognizedPoints(.all) else {
            return nil
        }
        var joints: [SwingBodyJoint: JointPoint] = [:]
        for (joint, name) in legacyBodyJointMap {
            if let point = recognizedPoints[name] {
                joints[joint] = JointPoint(
                    x: Double(point.location.x),
                    y: 1 - Double(point.location.y),
                    confidence: Double(point.confidence)
                )
            }
        }
        return joints.isEmpty ? nil : CourtPlayerPose(joints: joints)
    }

    private static func jointPoint(from joint: Joint) -> JointPoint {
        JointPoint(
            x: Double(joint.location.x),
            y: 1 - Double(joint.location.y),
            confidence: Double(joint.confidence)
        )
    }
}
