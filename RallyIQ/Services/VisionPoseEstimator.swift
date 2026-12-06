import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// On-device pose estimation backed by the modern Swift Vision API (iOS 18+):
/// `DetectHumanBodyPoseRequest` for the skeleton and `DetectHumanHandPoseRequest` for the
/// racquet-hand detail used to infer the racquet line and wrist cock. All work runs on the
/// Neural Engine; nothing leaves the device.
///
/// Vision reports normalized points with a lower-left origin; this estimator flips them to
/// the top-left convention (`y' = 1 − y`) used everywhere else in Swing Studio so they map
/// straight onto the camera preview.
struct VisionPoseEstimator: PoseEstimating {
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

    func bodyPose(in frame: CameraFrame) async throws -> [SwingBodyJoint: JointPoint]? {
        let request = DetectHumanBodyPoseRequest()
        let observations = try await request.perform(on: frame.pixelBuffer, orientation: frame.orientation)
        guard let observation = primaryObservation(observations) else { return nil }

        var joints: [SwingBodyJoint: JointPoint] = [:]
        for (joint, name) in Self.bodyJointMap {
            if let detected = observation.joint(for: name) {
                joints[joint] = jointPoint(from: detected)
            }
        }
        return joints.isEmpty ? nil : joints
    }

    func handPose(in frame: CameraFrame, nearNormalizedPoint wrist: CGPoint) async throws -> HandPoseSnapshot? {
        var request = DetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        let observations = try await request.perform(on: frame.pixelBuffer, orientation: frame.orientation)
        let pixelSize = orientedPixelSize(of: frame)
        guard let observation = closestHand(observations, to: wrist, pixelSize: pixelSize),
              let handWrist = observation.joint(for: .wrist),
              let indexMCP = observation.joint(for: .indexMCP),
              let middleMCP = observation.joint(for: .middleMCP),
              let littleMCP = observation.joint(for: .littleMCP) else {
            return nil
        }
        return HandPoseSnapshot(
            wrist: jointPoint(from: handWrist),
            indexMCP: jointPoint(from: indexMCP),
            middleMCP: jointPoint(from: middleMCP),
            littleMCP: jointPoint(from: littleMCP)
        )
    }

    // MARK: - Selection helpers

    /// With the phone behind the player the user is the closest person, so pick the
    /// observation with the largest neck→hip span.
    private func primaryObservation(_ observations: [HumanBodyPoseObservation]) -> HumanBodyPoseObservation? {
        observations.max { torsoSpan($0) < torsoSpan($1) }
    }

    private func torsoSpan(_ observation: HumanBodyPoseObservation) -> Double {
        guard let neck = observation.joint(for: .neck),
              let root = observation.joint(for: .root) else { return 0 }
        let dx = Double(neck.location.x - root.location.x)
        let dy = Double(neck.location.y - root.location.y)
        return (dx * dx + dy * dy).squareRoot()
    }

    private func closestHand(_ observations: [HumanHandPoseObservation], to wrist: CGPoint, pixelSize: (width: Double, height: Double)) -> HumanHandPoseObservation? {
        observations.min { handDistance($0, to: wrist, pixelSize: pixelSize) < handDistance($1, to: wrist, pixelSize: pixelSize) }
    }

    /// Distance from a detected hand's wrist to the body-pose wrist. Normalized deltas are scaled
    /// back to pixels first: on a non-16:9 (e.g. tall portrait) frame the two axes span very
    /// different pixel counts, so raw normalized distance under-weights the vertical axis and can
    /// pick the wrong hand. Scaling by the oriented pixel dimensions restores an isotropic metric.
    private func handDistance(_ observation: HumanHandPoseObservation, to wrist: CGPoint, pixelSize: (width: Double, height: Double)) -> Double {
        guard let detected = observation.joint(for: .wrist) else { return .greatestFiniteMagnitude }
        // Detected hand is lower-left origin; flip to top-left to match the body wrist.
        let detectedTopLeft = CGPoint(x: Double(detected.location.x), y: 1 - Double(detected.location.y))
        return Self.aspectScaledDistance(detectedTopLeft, wrist, pixelSize: pixelSize)
    }

    private func orientedPixelSize(of frame: CameraFrame) -> (width: Double, height: Double) {
        Self.orientedPixelSize(
            width: Double(CVPixelBufferGetWidth(frame.pixelBuffer)),
            height: Double(CVPixelBufferGetHeight(frame.pixelBuffer)),
            orientation: frame.orientation
        )
    }

    /// Frame pixel dimensions after `orientation` is applied — Vision reports normalized points in
    /// that oriented space, so a 90°/270° rotation swaps width and height. Pure for unit testing.
    static func orientedPixelSize(
        width: Double,
        height: Double,
        orientation: CGImagePropertyOrientation
    ) -> (width: Double, height: Double) {
        switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored:
            return (width: height, height: width)
        default:
            return (width: width, height: height)
        }
    }

    /// Distance between two top-left-origin normalized points, each delta scaled back to pixels so a
    /// non-16:9 (tall portrait) frame doesn't under-weight the vertical axis and pick the wrong
    /// racquet hand. Pure for unit testing.
    static func aspectScaledDistance(
        _ a: CGPoint,
        _ b: CGPoint,
        pixelSize: (width: Double, height: Double)
    ) -> Double {
        let dx = (Double(a.x) - Double(b.x)) * pixelSize.width
        let dy = (Double(a.y) - Double(b.y)) * pixelSize.height
        return (dx * dx + dy * dy).squareRoot()
    }

    private func jointPoint(from joint: Joint) -> JointPoint {
        JointPoint(
            x: Double(joint.location.x),
            y: 1 - Double(joint.location.y),
            confidence: Double(joint.confidence)
        )
    }
}
