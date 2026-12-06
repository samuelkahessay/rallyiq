import CoreGraphics
import CoreMedia
import XCTest
@testable import RallyIQ

final class CaptureFrameClockTests: XCTestCase {
    func testUsesFirstPresentationTimeAsZero() {
        var clock = CaptureFrameClock()

        XCTAssertEqual(clock.relativeTime(for: CMTime(seconds: 10, preferredTimescale: 600), fallback: 99), 0, accuracy: 0.001)
        XCTAssertEqual(clock.relativeTime(for: CMTime(seconds: 10.18, preferredTimescale: 600), fallback: 99), 0.18, accuracy: 0.001)
        XCTAssertEqual(clock.relativeTime(for: CMTime(seconds: 12.5, preferredTimescale: 600), fallback: 99), 2.5, accuracy: 0.001)
    }

    func testInvalidPresentationTimeDoesNotAnchorClockOrMixHostTimeWithPTS() {
        var clock = CaptureFrameClock()

        XCTAssertEqual(clock.relativeTime(for: .invalid, fallback: 100), 0, accuracy: 0.001)
        XCTAssertEqual(clock.relativeTime(for: .invalid, fallback: 100.18), 0.18, accuracy: 0.001)
        XCTAssertEqual(clock.relativeTime(for: CMTime(seconds: 4, preferredTimescale: 600), fallback: 99), 0, accuracy: 0.001)
    }

    func testInvalidPresentationTimeAfterValidAnchorDoesNotJumpToHostTime() {
        var clock = CaptureFrameClock()

        XCTAssertEqual(clock.relativeTime(for: CMTime(seconds: 10, preferredTimescale: 600), fallback: 100), 0, accuracy: 0.001)
        XCTAssertEqual(clock.relativeTime(for: .invalid, fallback: 5000), 0, accuracy: 0.001)
        XCTAssertEqual(clock.relativeTime(for: CMTime(seconds: 10.24, preferredTimescale: 600), fallback: 5000.24), 0.24, accuracy: 0.001)
    }
}

final class CourtPlayerPoseMapperTests: XCTestCase {
    private let sourceSize = CGSize(width: 1000, height: 500)

    func testUsesAnkleMidpointForFootpointAndLabelsLeftToRight() {
        let rightPlayer = CourtPlayerPose(joints: [
            .neck: jp(0.82, 0.20),
            .root: jp(0.84, 0.48),
            .leftAnkle: jp(0.80, 0.82),
            .rightAnkle: jp(0.90, 0.78)
        ])
        let leftPlayer = CourtPlayerPose(joints: [
            .neck: jp(0.22, 0.18),
            .root: jp(0.24, 0.46),
            .leftAnkle: jp(0.20, 0.74),
            .rightAnkle: jp(0.30, 0.76)
        ])

        let detections = CourtPlayerPoseMapper.detections(
            from: [rightPlayer, leftPlayer],
            sourceSize: sourceSize
        )

        XCTAssertEqual(detections.map(\.label), ["P1", "P2"])
        XCTAssertEqual(detections[0].footpoint.x, 250, accuracy: 0.001)
        XCTAssertEqual(detections[0].footpoint.y, 375, accuracy: 0.001)
        XCTAssertEqual(detections[1].footpoint.x, 850, accuracy: 0.001)
        XCTAssertEqual(detections[1].footpoint.y, 400, accuracy: 0.001)
    }

    func testFallsBackToBoundingBoxBottomCenterWhenAnklesAreMissing() {
        let pose = CourtPlayerPose(joints: [
            .neck: jp(0.40, 0.20),
            .leftHip: jp(0.34, 0.58),
            .rightHip: jp(0.50, 0.62)
        ])

        let detections = CourtPlayerPoseMapper.detections(from: [pose], sourceSize: sourceSize)

        XCTAssertEqual(detections.count, 1)
        XCTAssertEqual(detections[0].pixelRect.minX, 340, accuracy: 0.001)
        XCTAssertEqual(detections[0].pixelRect.maxY, 310, accuracy: 0.001)
        XCTAssertEqual(detections[0].footpoint.x, 420, accuracy: 0.001)
        XCTAssertEqual(detections[0].footpoint.y, 310, accuracy: 0.001)
    }

    func testUsesSingleVisibleAnkleWhenOtherFootIsOccluded() {
        // Only the left foot is visible; the right ankle is occluded. The visible
        // ankle is on the floor, so it — not the bounding-box bottom (knee/hip
        // level) — must define the footpoint.
        let pose = CourtPlayerPose(joints: [
            .neck: jp(0.40, 0.20),
            .leftHip: jp(0.36, 0.50),
            .rightHip: jp(0.46, 0.52),
            .leftKnee: jp(0.35, 0.68),
            .leftAnkle: jp(0.34, 0.90)
        ])

        let detections = CourtPlayerPoseMapper.detections(from: [pose], sourceSize: sourceSize)

        XCTAssertEqual(detections.count, 1)
        XCTAssertEqual(detections[0].footpoint.x, 340, accuracy: 0.001)
        XCTAssertEqual(detections[0].footpoint.y, 450, accuracy: 0.001)
    }

    func testExtrapolatesFootpointBelowKneesWhenAnklesOccluded() {
        // Both ankles are occluded but hips and knees are visible. The footpoint
        // must be extrapolated one shin below the knees toward the floor, not left
        // at knee/hip level (which would place the player too far up-court).
        let pose = CourtPlayerPose(joints: [
            .neck: jp(0.40, 0.20),
            .leftHip: jp(0.36, 0.50),
            .rightHip: jp(0.44, 0.50),
            .leftKnee: jp(0.36, 0.70),
            .rightKnee: jp(0.44, 0.70)
        ])

        let detections = CourtPlayerPoseMapper.detections(from: [pose], sourceSize: sourceSize)

        XCTAssertEqual(detections.count, 1)
        // Knee y = 0.70, hip y = 0.50 → extrapolated ankle y = 0.70 + (0.70 - 0.50) = 0.90.
        XCTAssertEqual(detections[0].footpoint.y, 450, accuracy: 0.001)
        // Bounding-box bottom (knee level) would only be 0.70 * 500 = 350; must be below it.
        XCTAssertGreaterThan(detections[0].footpoint.y, detections[0].pixelRect.maxY)
    }

    func testDropsPoseWithoutConfidentJoints() {
        let pose = CourtPlayerPose(joints: [
            .leftAnkle: jp(0.2, 0.8, confidence: 0.05),
            .rightAnkle: jp(0.3, 0.8, confidence: 0.05)
        ])

        XCTAssertTrue(CourtPlayerPoseMapper.detections(from: [pose], sourceSize: sourceSize).isEmpty)
    }

    // A leftmost LOW-confidence bystander (e.g. someone on the adjacent court seen through the
    // side glass) must not evict a real player. Keep the two most confident, then order those L→R —
    // matching PlayerStartSeed.seed, not "keep the two leftmost".
    func testKeepsTwoMostConfidentThenOrdersLeftToRight() {
        let detections = CourtPlayerPoseMapper.detections(
            from: [
                poseAt(x: 0.1, confidence: 0.3),  // leftmost, but weak — the bystander
                poseAt(x: 0.8, confidence: 0.9),  // strong, court-right
                poseAt(x: 0.5, confidence: 0.85)  // strong, court-middle
            ],
            sourceSize: sourceSize
        )

        XCTAssertEqual(detections.count, 2)
        XCTAssertEqual(detections.map(\.label), ["P1", "P2"])
        // The weak leftmost is dropped; the two strong survivors are ordered by foot x (0.5, 0.8).
        XCTAssertEqual(detections[0].footpoint.x, 500, accuracy: 0.001)
        XCTAssertEqual(detections[1].footpoint.x, 800, accuracy: 0.001)
    }

    func testEqualConfidenceKeepsAllWhenAtOrUnderLimit() {
        let detections = CourtPlayerPoseMapper.detections(
            from: [poseAt(x: 0.8, confidence: 0.9), poseAt(x: 0.2, confidence: 0.9)],
            sourceSize: sourceSize
        )
        XCTAssertEqual(detections.map(\.footpoint.x), [200, 800])
    }

    // The appearance provider sees only the surviving poses, court-left to court-right, and each
    // detection receives the signature computed for its own pose.
    func testAttachesAppearanceToTheSurvivingPosesInCourtOrder() {
        let left = PlayerAppearanceSignature(torso: [1], legs: [])
        let right = PlayerAppearanceSignature(torso: [0, 1], legs: [])
        var posesSeen: [[CourtPlayerPose]] = []

        let detections = CourtPlayerPoseMapper.detections(
            from: [
                poseAt(x: 0.1, confidence: 0.3),  // weak bystander, dropped
                poseAt(x: 0.8, confidence: 0.9),
                poseAt(x: 0.5, confidence: 0.85)
            ],
            sourceSize: sourceSize
        ) { poses in
            posesSeen.append(poses)
            return [left, right]
        }

        XCTAssertEqual(posesSeen.count, 1, "one pixel pass per frame")
        XCTAssertEqual(posesSeen[0].count, 2, "bystanders are never sampled")
        XCTAssertEqual(detections.map(\.appearance), [left, right])
    }

    func testDetectionsCarryNoAppearanceByDefault() {
        let detections = CourtPlayerPoseMapper.detections(from: [poseAt(x: 0.5, confidence: 0.9)], sourceSize: sourceSize)
        XCTAssertNil(detections.first?.appearance)
    }

    private func poseAt(x: Double, confidence: Double) -> CourtPlayerPose {
        CourtPlayerPose(joints: [
            .leftAnkle: jp(x - 0.02, 0.8, confidence: confidence),
            .rightAnkle: jp(x + 0.02, 0.8, confidence: confidence),
            .neck: jp(x, 0.2, confidence: confidence)
        ])
    }

    private func jp(_ x: Double, _ y: Double, confidence: Double = 0.9) -> JointPoint {
        JointPoint(x: x, y: y, confidence: confidence)
    }
}

final class PlayerStartSeedTests: XCTestCase {
    func testReturnsNilWhenFewerThanTwoDetections() {
        XCTAssertNil(PlayerStartSeed.seed(from: [], minimumConfidence: 0.3))
        XCTAssertNil(PlayerStartSeed.seed(from: [detection(x: 100, confidence: 0.9)], minimumConfidence: 0.3))
    }

    func testAssignsLeftmostToPlayer1AndRightmostToPlayer2RegardlessOfInputOrder() throws {
        let right = detection(x: 800, confidence: 0.9, id: "right")
        let left = detection(x: 200, confidence: 0.9, id: "left")

        let seed = try XCTUnwrap(PlayerStartSeed.seed(from: [right, left], minimumConfidence: 0.3))

        XCTAssertEqual(seed.player1.x, 200, accuracy: 0.001)
        XCTAssertEqual(seed.player2.x, 800, accuracy: 0.001)
    }

    func testExcludesDetectionsBelowMinimumConfidenceLeavingTooFew() {
        let confident = detection(x: 200, confidence: 0.9)
        let weak = detection(x: 800, confidence: 0.1)

        XCTAssertNil(PlayerStartSeed.seed(from: [confident, weak], minimumConfidence: 0.3))
    }

    func testPicksTwoHighestConfidenceThenOrdersLeftToRight() throws {
        // Three clear the bar; the middle one is the weakest and must be dropped,
        // then the two survivors are ordered by foot x — not by confidence.
        let right = detection(x: 800, confidence: 0.9, id: "right")
        let left = detection(x: 200, confidence: 0.8, id: "left")
        let middleWeakest = detection(x: 500, confidence: 0.4, id: "middle")

        let seed = try XCTUnwrap(PlayerStartSeed.seed(from: [right, left, middleWeakest], minimumConfidence: 0.3))

        XCTAssertEqual(seed.player1.x, 200, accuracy: 0.001)
        XCTAssertEqual(seed.player2.x, 800, accuracy: 0.001)
    }

    private func detection(x: Double, confidence: Double, id: String = "d") -> CourtPlayerDetection {
        CourtPlayerDetection(
            id: id,
            label: "P",
            pixelRect: CGRect(x: x - 20, y: 0, width: 40, height: 120),
            footpoint: CourtPoint(x: x, y: 100),
            confidence: confidence
        )
    }
}
