import CoreGraphics
import ImageIO
import XCTest
@testable import RallyIQ

final class SwingDetectorTests: XCTestCase {
    private func run(
        _ frames: [PoseFrame],
        handedness: PlayerHandedness = .right
    ) -> (windows: [SwingObservationWindow], phases: [SwingPhase]) {
        var detector = SwingDetector(handedness: handedness)
        var buffer = PoseHistoryBuffer()
        var windows: [SwingObservationWindow] = []
        var phases: [SwingPhase] = []
        for frame in frames {
            buffer.append(frame)
            switch detector.ingest(frame, history: buffer) {
            case .none:
                break
            case .phaseChanged(let phase):
                phases.append(phase)
            case .swingCompleted(let window):
                windows.append(window)
            }
        }
        return (windows, phases)
    }

    func testForehandSwingIsDetectedOnce() {
        let frames = SyntheticSwingFactory.swing(shot: .forehand)
        let result = run(frames)

        XCTAssertEqual(result.windows.count, 1)
        let window = try? XCTUnwrap(result.windows.first)
        XCTAssertNotNil(window?.phaseTimes[.contact])
        XCTAssertNotNil(window?.phaseTimes[.downswing])
        XCTAssertTrue(result.phases.contains(.downswing))
        XCTAssertTrue(result.phases.contains(.contact))
    }

    func testBackhandSwingIsDetectedOnce() {
        let frames = SyntheticSwingFactory.swing(shot: .backhand)
        let result = run(frames)
        XCTAssertEqual(result.windows.count, 1)
    }

    func testIdleMovementProducesNoSwing() {
        let frames = SyntheticSwingFactory.idleMovement(duration: 3.0)
        let result = run(frames)
        XCTAssertEqual(result.windows.count, 0)
    }

    func testTwoConsecutiveSwingsAreDetectedSeparately() {
        let first = SyntheticSwingFactory.swing(startTime: 0)
        let gap = SyntheticSwingFactory.idleMovement(startTime: first.last!.time + 1.0 / 60, duration: 0.6)
        let second = SyntheticSwingFactory.swing(startTime: gap.last!.time + 1.0 / 60)
        let result = run(first + gap + second)
        XCTAssertEqual(result.windows.count, 2)
    }

    func testLostTrackingDuringSwingAbortsWithoutCompletion() {
        // Keep prep + the start of the downswing, then lose the racquet wrist entirely.
        let full = SyntheticSwingFactory.swing(shot: .forehand)
        let kept = Array(full.prefix(while: { $0.time < 0.46 }))
        let blinded: [PoseFrame] = stride(from: 0.46, through: 1.0, by: 1.0 / 60).map { t in
            var joints = kept.last!.joints
            joints[.rightWrist] = JointPoint(x: 0.66, y: 0.5, confidence: 0.0)
            return PoseFrame(time: t, joints: joints)
        }
        let result = run(kept + blinded)
        XCTAssertEqual(result.windows.count, 0)
    }

    func testContactTimePrecedesFollowThrough() {
        let frames = SyntheticSwingFactory.swing(shot: .forehand)
        let window = run(frames).windows.first
        let contact = window?.phaseTimes[.contact]
        let follow = window?.phaseTimes[.followThrough]
        XCTAssertNotNil(contact)
        XCTAssertNotNil(follow)
        if let contact, let follow { XCTAssertLessThan(contact, follow) }
    }
}

final class CoachingCueSymbolMapTests: XCTestCase {
    func testCorrectiveSymbolPerFocusArea() {
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "prep", isReinforcing: false),
                       CoachingCueSymbol(systemImage: "arrow.up", label: "PREP", region: .shoulder, tone: .correct))
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "swing-path", isReinforcing: false),
                       CoachingCueSymbol(systemImage: "wind", label: "SMOOTH", region: .wrist, tone: .correct))
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "contact", isReinforcing: false),
                       CoachingCueSymbol(systemImage: "bolt.fill", label: "SNAP", region: .wrist, tone: .correct))
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "follow-through", isReinforcing: false),
                       CoachingCueSymbol(systemImage: "arrow.up.right", label: "EXTEND", region: .wrist, tone: .correct))
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "footwork", isReinforcing: false),
                       CoachingCueSymbol(systemImage: "figure.run", label: "MOVE", region: .root, tone: .correct))
    }

    func testReinforcingSwapsToGreenCheckKeepingRegion() {
        // Praise for a good follow-through must NOT show the "extend more" arrow.
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "follow-through", isReinforcing: true),
                       CoachingCueSymbol(systemImage: "checkmark.circle.fill", label: "GOOD", region: .wrist, tone: .reinforce))
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "prep", isReinforcing: true),
                       CoachingCueSymbol(systemImage: "checkmark.circle.fill", label: "GOOD", region: .shoulder, tone: .reinforce))
    }

    func testMapsMobilityMovementAliasToMove() {
        XCTAssertEqual(CoachingCueSymbolMap.symbol(forFocusArea: "movement", isReinforcing: false),
                       CoachingCueSymbol(systemImage: "figure.run", label: "MOVE", region: .root, tone: .correct))
    }

    func testReturnsNilForNilOrUnknownFocusArea() {
        XCTAssertNil(CoachingCueSymbolMap.symbol(forFocusArea: nil, isReinforcing: false))
        XCTAssertNil(CoachingCueSymbolMap.symbol(forFocusArea: "elbow-wibble", isReinforcing: true))
    }

    // MARK: - Handedness- and mirror-aware directional arrow

    private func extendArrow(handedness: PlayerHandedness, mirrored: Bool) -> String? {
        CoachingCueSymbolMap.symbol(
            forFocusArea: "follow-through",
            isReinforcing: false,
            handedness: handedness,
            isPreviewMirrored: mirrored
        )?.systemImage
    }

    func testFollowThroughArrowPointsToHittingSidePerHandedness() {
        // Right-hander extends to screen-right; a left-hander mirrors to screen-left.
        XCTAssertEqual(extendArrow(handedness: .right, mirrored: false), "arrow.up.right")
        XCTAssertEqual(extendArrow(handedness: .left, mirrored: false), "arrow.up.left")
    }

    func testFollowThroughArrowFlipsWithFrontCameraMirror() {
        // Front-camera preview is mirrored: the on-screen side flips once more (handedness XOR mirror).
        XCTAssertEqual(extendArrow(handedness: .right, mirrored: true), "arrow.up.left")
        XCTAssertEqual(extendArrow(handedness: .left, mirrored: true), "arrow.up.right")
    }

    func testNonDirectionalSymbolsIgnoreHandednessAndMirror() {
        // Prep is a plain "up" — handedness/mirror must not rewrite non-directional cues.
        for handedness in PlayerHandedness.allCases {
            for mirrored in [false, true] {
                XCTAssertEqual(
                    CoachingCueSymbolMap.symbol(forFocusArea: "prep", isReinforcing: false,
                                                handedness: handedness, isPreviewMirrored: mirrored),
                    CoachingCueSymbol(systemImage: "arrow.up", label: "PREP", region: .shoulder, tone: .correct)
                )
            }
        }
    }

    func testReinforcingCheckIsHandednessIndependent() {
        // A praised follow-through is always the green check, whatever the hitting side.
        XCTAssertEqual(
            CoachingCueSymbolMap.symbol(forFocusArea: "follow-through", isReinforcing: true,
                                        handedness: .left, isPreviewMirrored: true),
            CoachingCueSymbol(systemImage: "checkmark.circle.fill", label: "GOOD", region: .wrist, tone: .reinforce)
        )
    }
}

/// A collapsed close-up torso is a tiny normalizer that amplifies pixel jitter into a huge
/// "speed" and fabricates contact peaks (the 3→6 counter jump). Frames whose torso is out of a
/// plausible band must be held/rejected before normalizing.
final class SwingTorsoGatingTests: XCTestCase {
    /// Two frames with a given torso length and a horizontal wrist move, so `normalizedSpeed`
    /// has an earlier and a recent sample to differentiate.
    private func buffer(torso: Double) -> PoseHistoryBuffer {
        var buffer = PoseHistoryBuffer()
        let neckY = 0.30
        let rootY = neckY + torso                        // vertical torso of exactly `torso`
        func frame(time: TimeInterval, wristX: Double) -> PoseFrame {
            let jp = { (x: Double, y: Double) in JointPoint(x: x, y: y, confidence: 0.9) }
            return PoseFrame(time: time, joints: [
                .neck: jp(0.50, neckY),
                .root: jp(0.50, rootY),
                .rightWrist: jp(wristX, 0.20)
            ])
        }
        buffer.append(frame(time: 0.0, wristX: 0.50))
        buffer.append(frame(time: 0.1, wristX: 0.60))     // moved 0.10 image units in 0.1s → 1.0/s
        return buffer
    }

    func testNormalizedSpeedRejectsTorsoBelowBand() {
        let tiny = buffer(torso: 0.03)                    // collapsed close-up
        // Ungated: the tiny torso amplifies a modest move into an enormous speed.
        XCTAssertNotNil(tiny.normalizedSpeed(of: .rightWrist, at: 0.1, window: 0.1))
        // Gated: torso is outside the plausible band → rejected.
        XCTAssertNil(tiny.normalizedSpeed(of: .rightWrist, at: 0.1, window: 0.1, torsoBand: 0.08...0.9))
    }

    func testNormalizedSpeedAcceptsTorsoWithinBand() {
        let normal = buffer(torso: 0.24)                  // full-body match distance
        let speed = normal.normalizedSpeed(of: .rightWrist, at: 0.1, window: 0.1, torsoBand: 0.08...0.9)
        XCTAssertEqual(try XCTUnwrap(speed), 1.0 / 0.24, accuracy: 1e-6)
    }

    private func runFalseContactSequence(configuration: SwingDetectorConfiguration) -> Int {
        // A near-stationary wrist held above a *tiny* torso, then a small quick twitch and a stop:
        // physically a non-swing, but the tiny normalizer inflates the twitch past the swing
        // thresholds unless the torso band gates it out.
        var detector = SwingDetector(configuration: configuration, handedness: .right)
        var buffer = PoseHistoryBuffer()
        let dt = 1.0 / 60.0
        let torso = 0.03
        var frames: [PoseFrame] = []
        var t = 0.0
        func push(wristX: Double) {
            let jp = { (x: Double, y: Double) in JointPoint(x: x, y: y, confidence: 0.9) }
            frames.append(PoseFrame(time: t, joints: [
                .neck: jp(0.50, 0.30),
                .root: jp(0.50, 0.30 + torso),
                .rightWrist: jp(wristX, 0.20)             // held well above the (tiny) hips
            ]))
            t += dt
        }
        for _ in 0..<20 { push(wristX: 0.50) }            // prep: armed, ~zero speed
        var x = 0.50
        for _ in 0..<8 { x += 0.0025; push(wristX: x) }    // twitch: 0.15 img/s → 5.0 torso/s (peak)
        for _ in 0..<25 { push(wristX: x) }                // stop → deceleration → false contact
        var swings = 0
        for frame in frames {
            buffer.append(frame)
            if case .swingCompleted = detector.ingest(frame, history: buffer) { swings += 1 }
        }
        return swings
    }

    func testTinyTorsoTwitchIsNotCountedAsASwing() {
        XCTAssertEqual(runFalseContactSequence(configuration: SwingDetectorConfiguration()), 0,
                       "a jitter twitch under a collapsed torso must not register a swing")
    }

    func testSameTwitchWouldFalselyFireWithoutTheTorsoGate() {
        // Prove the gate — not some other guard — is what suppresses the false swing: widen the band
        // to accept the tiny torso and the identical input now fabricates a contact peak.
        var ungated = SwingDetectorConfiguration()
        ungated.minTorsoLength = 0.0
        ungated.maxTorsoLength = .greatestFiniteMagnitude
        XCTAssertGreaterThanOrEqual(runFalseContactSequence(configuration: ungated), 1)
    }
}

final class CoachingCueToneTests: XCTestCase {
    func testReinforcingWhenMatchingDeviationIsPositive() {
        let deviations = [MetricDeviation(key: .followThroughExtension, zScore: 1.4)]
        XCTAssertEqual(CoachingCueTone.isReinforcing(focusArea: "follow-through", deviations: deviations), true)
    }

    func testCorrectingWhenMatchingDeviationIsNegative() {
        let deviations = [MetricDeviation(key: .peakWristSpeed, zScore: -1.8)]
        XCTAssertEqual(CoachingCueTone.isReinforcing(focusArea: "contact", deviations: deviations), false)
    }

    func testNilWhenNoDeviationMatchesTheFocusArea() {
        let deviations = [MetricDeviation(key: .peakWristSpeed, zScore: -1.8)]
        XCTAssertNil(CoachingCueTone.isReinforcing(focusArea: "follow-through", deviations: deviations))
        XCTAssertNil(CoachingCueTone.isReinforcing(focusArea: "prep", deviations: []))
    }

    func testUsesStrongestMatchingDeviationForSharedPrepFocus() {
        // prep spans three metrics; deviations arrive sorted by |z| desc, so the first match wins.
        let deviations = [
            MetricDeviation(key: .prepEarliness, zScore: -2.2),
            MetricDeviation(key: .prepHeight, zScore: 1.1)
        ]
        XCTAssertEqual(CoachingCueTone.isReinforcing(focusArea: "prep", deviations: deviations), false)
    }
}

final class MetricKeyFocusAreaTests: XCTestCase {
    func testEachMetricMapsToItsFocusArea() {
        XCTAssertEqual(SwingMetricsBaseline.MetricKey.prepHeight.focusArea, "prep")
        XCTAssertEqual(SwingMetricsBaseline.MetricKey.prepEarliness.focusArea, "prep")
        XCTAssertEqual(SwingMetricsBaseline.MetricKey.elbowPrepAngle.focusArea, "prep")
        XCTAssertEqual(SwingMetricsBaseline.MetricKey.pathSmoothness.focusArea, "swing-path")
        XCTAssertEqual(SwingMetricsBaseline.MetricKey.followThroughExtension.focusArea, "follow-through")
        XCTAssertEqual(SwingMetricsBaseline.MetricKey.peakWristSpeed.focusArea, "contact")
    }
}

/// The live overlay must not draw a confident skeleton (or extend the wrist trail) from a
/// partial/invalid body — the failure seen on video when the player reaches for the phone and an
/// arm/face close-up still rendered a full garbage skeleton.
final class SwingPoseGatingTests: XCTestCase {
    private func pose(_ joints: [SwingBodyJoint: (Double, Double)]) -> PoseFrame {
        var mapped: [SwingBodyJoint: JointPoint] = [:]
        for (joint, p) in joints { mapped[joint] = JointPoint(x: p.0, y: p.1, confidence: 0.9) }
        return PoseFrame(time: 0, joints: mapped)
    }

    func testFullBodyVisibleWhenBothShoulderAndHipLinesResolve() {
        let full = pose([
            .leftShoulder: (0.4, 0.3), .rightShoulder: (0.6, 0.3),
            .leftHip: (0.42, 0.6), .rightHip: (0.58, 0.6)
        ])
        XCTAssertTrue(full.isFullBodyVisible)
    }

    func testPartialBodyIsNotFullBodyVisible() {
        // Arm only (shoulders + wrist, no hips) — the phone-pickup case.
        let armOnly = pose([
            .leftShoulder: (0.4, 0.3), .rightShoulder: (0.6, 0.3),
            .rightElbow: (0.7, 0.4), .rightWrist: (0.8, 0.5)
        ])
        XCTAssertFalse(armOnly.isFullBodyVisible)
        // Legs only (hips + knees, no shoulders).
        let legsOnly = pose([
            .leftHip: (0.42, 0.6), .rightHip: (0.58, 0.6),
            .leftKnee: (0.42, 0.8), .rightKnee: (0.58, 0.8)
        ])
        XCTAssertFalse(legsOnly.isFullBodyVisible)
    }

    func testPoseOverlayUpdateSuppressesInvalidPoseAndTrail() {
        let armOnly = pose([.rightShoulder: (0.6, 0.3), .rightWrist: (0.8, 0.5)])
        let update = LiveVisionEngine.poseOverlayUpdate(for: armOnly, handedness: .right)
        XCTAssertNil(update.pose, "an invalid/partial body must not publish a skeleton")
        XCTAssertNil(update.appendWrist, "the wrist trail must not extend on an invalid body")
        XCTAssertFalse(update.bodyVisible)
    }

    func testPoseOverlayUpdatePublishesValidPoseAndWrist() {
        let full = pose([
            .leftShoulder: (0.4, 0.3), .rightShoulder: (0.6, 0.3),
            .leftHip: (0.42, 0.6), .rightHip: (0.58, 0.6),
            .rightWrist: (0.8, 0.5)
        ])
        let update = LiveVisionEngine.poseOverlayUpdate(for: full, handedness: .right)
        XCTAssertNotNil(update.pose)
        XCTAssertEqual(update.appendWrist, PlanarVector(x: 0.8, y: 0.5))
        XCTAssertTrue(update.bodyVisible)
    }
}

// Aspect-correct racquet-hand selection. The Vision hand-pose call is device-only, but the
// two pure cores it relies on — the orientation dimension-swap and the pixel-scaled distance —
// are unit-tested here.
final class VisionPoseAspectTests: XCTestCase {
    func testOrientedPixelSizeSwapsForNinetyDegreeRotation() {
        XCTAssertEqual(VisionPoseEstimator.orientedPixelSize(width: 1920, height: 1080, orientation: .up).width, 1920, accuracy: 0.001)
        let rotated = VisionPoseEstimator.orientedPixelSize(width: 1920, height: 1080, orientation: .right)
        XCTAssertEqual(rotated.width, 1080, accuracy: 0.001)
        XCTAssertEqual(rotated.height, 1920, accuracy: 0.001)
    }

    func testAspectScaledDistanceWeightsVerticalByPixelHeightOnPortrait() {
        // Portrait frame (1080w x 1920h): the same normalized delta must count for MORE vertically,
        // so a vertically-offset hand is farther than a horizontally-offset one — the fix that stops
        // portrait clips selecting the wrong racquet hand.
        let base = CGPoint(x: 0.5, y: 0.5)
        let size = (width: 1080.0, height: 1920.0)
        let vertical = VisionPoseEstimator.aspectScaledDistance(CGPoint(x: 0.5, y: 0.6), base, pixelSize: size)
        let horizontal = VisionPoseEstimator.aspectScaledDistance(CGPoint(x: 0.6, y: 0.5), base, pixelSize: size)
        XCTAssertEqual(vertical, 192, accuracy: 0.001)
        XCTAssertEqual(horizontal, 108, accuracy: 0.001)
        XCTAssertGreaterThan(vertical, horizontal)
    }
}
