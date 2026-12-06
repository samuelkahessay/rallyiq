import Foundation
@testable import RallyIQ

/// Generates synthetic `PoseFrame` sequences with known kinematics so the swing detector
/// and metrics calculator can be tested without a camera. Joints are emitted in the same
/// normalized image convention the real estimator uses (origin top-left, +y down).
enum SyntheticSwingFactory {
    struct Layout {
        var neck = PlanarVector(x: 0.50, y: 0.31)
        var leftShoulder = PlanarVector(x: 0.42, y: 0.32)
        var rightShoulder = PlanarVector(x: 0.58, y: 0.32)
        var root = PlanarVector(x: 0.50, y: 0.55)
        var leftHip = PlanarVector(x: 0.45, y: 0.55)
        var rightHip = PlanarVector(x: 0.55, y: 0.55)
        var leftKnee = PlanarVector(x: 0.45, y: 0.72)
        var rightKnee = PlanarVector(x: 0.55, y: 0.72)
        var leftAnkle = PlanarVector(x: 0.45, y: 0.90)
        var rightAnkle = PlanarVector(x: 0.55, y: 0.90)
    }

    /// A complete forehand or backhand for the given handedness, starting at `startTime`.
    static func swing(
        shot: SwingShotType = .forehand,
        handedness: PlayerHandedness = .right,
        startTime: TimeInterval = 0,
        sampleRate: Double = 60,
        includeHand: Bool = false,
        layout: Layout = Layout()
    ) -> [PoseFrame] {
        let dt = 1.0 / sampleRate
        let racquetSidePositive = (handedness == .right) == (shot == .forehand)
        let sideSign = racquetSidePositive ? 1.0 : -1.0

        // Key wrist waypoints (mirrored to the contact side).
        let prepWrist = PlanarVector(x: 0.50 + sideSign * 0.22, y: 0.28)
        let contactWrist = PlanarVector(x: 0.50 + sideSign * 0.16, y: 0.52)
        let finishWrist = PlanarVector(x: 0.50 - sideSign * 0.10, y: 0.30)

        var frames: [PoseFrame] = []
        var t = startTime

        func emit(wrist: PlanarVector) {
            let elbow = PlanarVector.midpoint(
                handedness == .right ? layout.rightShoulder : layout.leftShoulder,
                wrist
            )
            frames.append(makeFrame(time: t, wrist: wrist, elbow: elbow,
                                    handedness: handedness, includeHand: includeHand, layout: layout))
            t += dt
        }

        // Prep: hold the racquet up and back.
        for _ in 0..<Int(0.40 * sampleRate) { emit(wrist: prepWrist) }
        // Downswing: smoothstep prep → contact (speed peaks mid-swing, →0 at contact).
        let downCount = Int(0.18 * sampleRate)
        for i in 0...downCount {
            let u = Double(i) / Double(downCount)
            emit(wrist: lerp(prepWrist, contactWrist, smoothstep(u)))
        }
        // Follow-through: contact → finish, then settle.
        let followCount = Int(0.30 * sampleRate)
        for i in 1...followCount {
            let u = Double(i) / Double(followCount)
            emit(wrist: lerp(contactWrist, finishWrist, smoothstep(u)))
        }
        for _ in 0..<Int(0.35 * sampleRate) { emit(wrist: finishWrist) }

        return frames
    }

    /// A non-swing sequence: the player shuffles with the racquet held low, used to verify
    /// the detector does not fire false positives.
    static func idleMovement(
        handedness: PlayerHandedness = .right,
        startTime: TimeInterval = 0,
        sampleRate: Double = 60,
        duration: TimeInterval = 2.0,
        layout: Layout = Layout()
    ) -> [PoseFrame] {
        let dt = 1.0 / sampleRate
        var frames: [PoseFrame] = []
        let count = Int(duration * sampleRate)
        for i in 0..<count {
            let t = startTime + Double(i) * dt
            // Wrist stays below the hips, drifting slowly side to side.
            let wrist = PlanarVector(x: 0.55 + 0.03 * sin(Double(i) * 0.2), y: 0.66)
            let elbow = PlanarVector(x: 0.57, y: 0.50)
            frames.append(makeFrame(time: t, wrist: wrist, elbow: elbow,
                                    handedness: handedness, includeHand: false, layout: layout))
        }
        return frames
    }

    // MARK: - Frame assembly

    private static func makeFrame(
        time: TimeInterval,
        wrist: PlanarVector,
        elbow: PlanarVector,
        handedness: PlayerHandedness,
        includeHand: Bool,
        layout: Layout
    ) -> PoseFrame {
        var joints: [SwingBodyJoint: JointPoint] = [
            .nose: jp(PlanarVector(x: 0.50, y: 0.24)),
            .neck: jp(layout.neck),
            .leftShoulder: jp(layout.leftShoulder),
            .rightShoulder: jp(layout.rightShoulder),
            .root: jp(layout.root),
            .leftHip: jp(layout.leftHip),
            .rightHip: jp(layout.rightHip),
            .leftKnee: jp(layout.leftKnee),
            .rightKnee: jp(layout.rightKnee),
            .leftAnkle: jp(layout.leftAnkle),
            .rightAnkle: jp(layout.rightAnkle)
        ]
        // The non-racquet arm stays tucked; the racquet arm carries the motion.
        if handedness == .right {
            joints[.rightElbow] = jp(elbow)
            joints[.rightWrist] = jp(wrist)
            joints[.leftElbow] = jp(PlanarVector(x: 0.40, y: 0.46))
            joints[.leftWrist] = jp(PlanarVector(x: 0.42, y: 0.55))
        } else {
            joints[.leftElbow] = jp(elbow)
            joints[.leftWrist] = jp(wrist)
            joints[.rightElbow] = jp(PlanarVector(x: 0.60, y: 0.46))
            joints[.rightWrist] = jp(PlanarVector(x: 0.58, y: 0.55))
        }

        var hand: HandPoseSnapshot?
        if includeHand {
            // A modestly cocked wrist: knuckle line angled off the forearm.
            let forearm = (wrist - elbow).normalized()
            let knuckleDir = forearm.rotated(by: 0.5)
            hand = HandPoseSnapshot(
                wrist: jp(wrist),
                indexMCP: jp(wrist + knuckleDir * 0.05),
                middleMCP: jp(wrist + knuckleDir * 0.045),
                littleMCP: jp(wrist + knuckleDir * 0.04)
            )
        }

        return PoseFrame(time: time, joints: joints, hand: hand)
    }

    private static func jp(_ v: PlanarVector, confidence: Double = 0.92) -> JointPoint {
        JointPoint(x: v.x, y: v.y, confidence: confidence)
    }

    private static func smoothstep(_ u: Double) -> Double {
        let c = max(0, min(1, u))
        return c * c * (3 - 2 * c)
    }

    private static func lerp(_ a: PlanarVector, _ b: PlanarVector, _ t: Double) -> PlanarVector {
        a + (b - a) * t
    }
}
