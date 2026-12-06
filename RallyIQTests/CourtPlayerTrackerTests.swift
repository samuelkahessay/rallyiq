import CoreGraphics
import simd
import XCTest
@testable import RallyIQ

final class CourtPlayerTrackerTests: XCTestCase {
    private let homography = CourtHomography(
        courtToPixel: simd_double3x3(columns: (
            SIMD3<Double>(100, 0, 0),
            SIMD3<Double>(0, 100, 0),
            SIMD3<Double>(0, 0, 1)
        ))
    )

    func testSeedsTracksAfterTwoConsecutiveTwoDetectionTicksSortedByCourtSide() {
        var tracker = CourtPlayerTracker()

        let first = tracker.update(
            detections: [detection(at: SIMD2(4.9, 6.2)), detection(at: SIMD2(1.4, 6.1))],
            time: 0,
            homography: homography
        )
        let second = tracker.update(
            detections: [detection(at: SIMD2(5.0, 6.25)), detection(at: SIMD2(1.5, 6.15))],
            time: 0.2,
            homography: homography
        )

        XCTAssertTrue(first.players.isEmpty)
        XCTAssertEqual(second.players.map(\.slot), [.player1, .player2])
        XCTAssertEqual(second.players[0].courtPositionM.x, 1.5, accuracy: 0.001)
        XCTAssertEqual(second.players[1].courtPositionM.x, 5.0, accuracy: 0.001)
    }

    func testRejectsDetectionsOutsideCourtMargin() {
        var tracker = CourtPlayerTracker()

        _ = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(8.0, 6.0))],
            time: 0,
            homography: homography
        )
        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(1.6, 6.0)), detection(at: SIMD2(8.0, 6.1))],
            time: 0.2,
            homography: homography
        )

        XCTAssertTrue(snapshot.players.isEmpty)
    }

    func testKeepsIdentityThroughAmbiguousCrossingAndRecordsSwapRisk() {
        var tracker = seededTracker()

        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(3.30, 6.0)), detection(at: SIMD2(3.10, 6.0))],
            time: 0.4,
            homography: homography
        )

        XCTAssertEqual(snapshot.players.map(\.slot), [.player1, .player2])
        XCTAssertLessThan(snapshot.players[0].courtPositionM.x, snapshot.players[1].courtPositionM.x)
        XCTAssertTrue(snapshot.diagnostics.identityUncertain)
        XCTAssertEqual(snapshot.diagnostics.swapRiskCount, 1)
    }

    func testJumpGateRejectsImplausibleTeleportAndCoasts() {
        var tracker = seededTracker()

        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(1.55, 6.05)), detection(at: SIMD2(6.3, 0.1))],
            time: 0.4,
            homography: homography
        )

        let player2 = tryUnwrap(snapshot.players.first { $0.slot == .player2 })
        XCTAssertTrue(player2.isCoasting)
        XCTAssertGreaterThan(player2.courtPositionM.y, 5.5)
    }

    func testCoastsThenDropsLostTrackAfterOnePointTwoSeconds() {
        var tracker = seededTracker()

        let coasting = tracker.update(
            detections: [detection(at: SIMD2(1.55, 6.05))],
            time: 0.4,
            homography: homography
        )
        let expired = tracker.update(
            detections: [detection(at: SIMD2(1.6, 6.1))],
            time: 1.7,
            homography: homography
        )

        XCTAssertNotNil(coasting.players.first { $0.slot == .player2 && $0.isCoasting })
        XCTAssertNil(expired.players.first { $0.slot == .player2 })
    }

    func testComputesTDistanceForTrackedPlayers() {
        var tracker = CourtPlayerTracker()
        let t = SIMD2<Double>(
            Double(SquashCourtGeometry.tPointM.x),
            Double(SquashCourtGeometry.tPointM.y)
        )

        _ = tracker.update(
            detections: [detection(at: SIMD2(1.0, 5.44)), detection(at: t)],
            time: 0,
            homography: homography
        )
        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(1.0, 5.44)), detection(at: t)],
            time: 0.2,
            homography: homography
        )

        let player2 = tryUnwrap(snapshot.players.first { $0.slot == .player2 })
        XCTAssertEqual(player2.tDistanceM, 0, accuracy: 0.001)
    }

    func testLoneDetectionNearPlayerTwoUpdatesPlayerTwoWhilePlayerOneCoasts() {
        var tracker = seededTracker()

        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(5.05, 6.1))],
            time: 0.4,
            homography: homography
        )

        let player1 = tryUnwrap(snapshot.players.first { $0.slot == .player1 })
        let player2 = tryUnwrap(snapshot.players.first { $0.slot == .player2 })
        XCTAssertTrue(player1.isCoasting)
        XCTAssertFalse(player2.isCoasting)
        XCTAssertEqual(player2.courtPositionM.x, 5.05, accuracy: 0.001)
        XCTAssertEqual(player2.courtPositionM.y, 6.1, accuracy: 0.001)
    }

    func testReadoptsLostSlotFromSeparatedSpareDetection() {
        var tracker = seededTracker()

        _ = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0))],
            time: 0.4,
            homography: homography
        )
        let expired = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0))],
            time: 1.7,
            homography: homography
        )
        let readopted = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(4.6, 5.8))],
            time: 1.9,
            homography: homography
        )

        XCTAssertNil(expired.players.first { $0.slot == .player2 })
        let player2 = tryUnwrap(readopted.players.first { $0.slot == .player2 })
        XCTAssertEqual(player2.courtPositionM.x, 4.6, accuracy: 0.001)
        XCTAssertEqual(player2.courtPositionM.y, 5.8, accuracy: 0.001)
        XCTAssertTrue(readopted.diagnostics.identityUncertain)
    }

    func testSeedDebounceHoldsAfterSimultaneousTotalTrackLoss() {
        var tracker = seededTracker()

        // Both players vanish; coast twice, then two implausible far detections
        // arrive on the exact tick both tracks expire.
        _ = tracker.update(detections: [], time: 0.7, homography: homography)
        _ = tracker.update(detections: [], time: 1.2, homography: homography)
        let lossTick = tracker.update(
            detections: [detection(at: SIMD2(3.0, 0.3)), detection(at: SIMD2(3.6, 0.4))],
            time: 1.45,
            homography: homography
        )
        let firstUnseededTick = tracker.update(
            detections: [detection(at: SIMD2(3.0, 0.35)), detection(at: SIMD2(3.6, 0.45))],
            time: 1.65,
            homography: homography
        )
        let secondUnseededTick = tracker.update(
            detections: [detection(at: SIMD2(3.0, 0.4)), detection(at: SIMD2(3.6, 0.5))],
            time: 1.85,
            homography: homography
        )

        XCTAssertTrue(lossTick.players.isEmpty)
        XCTAssertTrue(firstUnseededTick.players.isEmpty, "Seed debounce must hold on the first unseeded tick")
        XCTAssertEqual(secondUnseededTick.players.map(\.slot), [.player1, .player2])
    }

    // The FIRST seed of a session has no prior identity to confuse, so it is certain.
    func testFirstSeedIsNotIdentityUncertain() {
        var tracker = CourtPlayerTracker()
        _ = tracker.update(
            detections: [detection(at: SIMD2(1.4, 6.0)), detection(at: SIMD2(5.1, 6.0))],
            time: 0, homography: homography
        )
        let seeded = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0))],
            time: 0.2, homography: homography
        )
        XCTAssertEqual(seeded.players.map(\.slot), [.player1, .player2])
        XCTAssertFalse(seeded.diagnostics.identityUncertain)
    }

    // After a full dropout the tracker re-seeds by pure court-x, so which player is which is a
    // GUESS — snapshots must be flagged identityUncertain (as readopt already does), so downstream
    // mobility isn't silently attributed to the wrong slot.
    func testReseedAfterTotalDropoutFlagsIdentityUncertain() {
        var tracker = seededTracker() // first (certain) seed at t=0/0.2
        _ = tracker.update(detections: [], time: 0.7, homography: homography)
        _ = tracker.update(detections: [], time: 1.2, homography: homography)
        let expired = tracker.update(detections: [], time: 1.7, homography: homography) // both expire
        let firstReseedTick = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0))],
            time: 1.9, homography: homography
        )
        let reseeded = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0))],
            time: 2.1, homography: homography
        )
        XCTAssertTrue(expired.players.isEmpty)
        XCTAssertTrue(firstReseedTick.players.isEmpty, "seed debounce holds one tick")
        XCTAssertEqual(reseeded.players.map(\.slot), [.player1, .player2])
        XCTAssertTrue(reseeded.diagnostics.identityUncertain, "a re-seed after a full dropout is an identity guess")
    }

    func testVelocityEstimateConvergesToTrueSpeedUnderConstantMotion() {
        var tracker = CourtPlayerTracker()
        let configuration = CourtPlayerTracker.Configuration()
        let speed = 1.5
        let dt = 0.2
        var time: TimeInterval = 0

        // Player 1 moves up-court at a constant speed; player 2 stands still.
        for tick in 0...20 {
            time = Double(tick) * dt
            _ = tracker.update(
                detections: [
                    detection(at: SIMD2(1.5, 2.0 + speed * time)),
                    detection(at: SIMD2(5.0, 6.0))
                ],
                time: time,
                homography: homography
            )
        }

        // Drop player 1 for one tick: the coast advance is velocity * decay * dt,
        // so the internal speed estimate can be backed out of the displacement.
        let lastMeasuredY = 2.0 + speed * time
        let coasted = tracker.update(
            detections: [detection(at: SIMD2(5.0, 6.0))],
            time: time + dt,
            homography: homography
        )

        let player1 = tryUnwrap(coasted.players.first { $0.slot == .player1 })
        XCTAssertTrue(player1.isCoasting)
        let decay = exp(-dt / configuration.velocityDecayTau)
        let impliedSpeed = (player1.courtPositionM.y - lastMeasuredY) / (decay * dt)
        XCTAssertEqual(impliedSpeed, speed, accuracy: speed * 0.1)
    }

    func testRejectsDetectionsBelowConfidenceFloorForSeeding() {
        var tracker = CourtPlayerTracker()

        // Each tick carries one strong detection and one below the seed confidence
        // floor. The weak detection must not count as a candidate, so the tracker
        // never sees two valid detections and never seeds.
        _ = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0), confidence: 0.15)],
            time: 0,
            homography: homography
        )
        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0), confidence: 0.15)],
            time: 0.2,
            homography: homography
        )

        XCTAssertTrue(snapshot.players.isEmpty)
    }

    func testReadoptsLostSlotFromNearSpareOnlyAfterPersistenceDebounce() {
        var tracker = seededTracker()

        // Player 2 vanishes long enough to expire.
        _ = tracker.update(detections: [detection(at: SIMD2(1.5, 6.0))], time: 0.4, homography: homography)
        let expired = tracker.update(detections: [detection(at: SIMD2(1.5, 6.0))], time: 1.7, homography: homography)

        // A spare closer than readoptionSeparationM (1.0m < 1.5m) appears. The
        // first tick must not re-seed — it could be a ghost duplicate of player 1.
        let firstNearTick = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(2.5, 6.0))],
            time: 1.9,
            homography: homography
        )
        // It persists for a second consecutive tick, so two players genuinely stand
        // close together and the lost slot is re-adopted (identity is a guess).
        let secondNearTick = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(2.5, 6.0))],
            time: 2.1,
            homography: homography
        )

        XCTAssertNil(expired.players.first { $0.slot == .player2 })
        XCTAssertNil(firstNearTick.players.first { $0.slot == .player2 })
        let player2 = tryUnwrap(secondNearTick.players.first { $0.slot == .player2 })
        XCTAssertEqual(player2.courtPositionM.x, 2.5, accuracy: 0.001)
        XCTAssertTrue(secondNearTick.diagnostics.identityUncertain)
    }

    private func seededTracker() -> CourtPlayerTracker {
        var tracker = CourtPlayerTracker()
        _ = tracker.update(
            detections: [detection(at: SIMD2(1.4, 6.0)), detection(at: SIMD2(5.1, 6.0))],
            time: 0,
            homography: homography
        )
        _ = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0))],
            time: 0.2,
            homography: homography
        )
        return tracker
    }

    private func detection(at courtMeters: SIMD2<Double>, confidence: Double = 0.85) -> CourtPlayerDetection {
        let pixel = homography.pixel(forCourtMeters: courtMeters)
        return CourtPlayerDetection(
            id: UUID().uuidString,
            label: "P",
            pixelRect: CGRect(x: pixel.x - 20, y: pixel.y - 120, width: 40, height: 120),
            footpoint: pixel,
            confidence: confidence
        )
    }

    private func tryUnwrap<T>(
        _ value: T?,
        file: StaticString = #filePath,
        line: UInt = #line
    ) -> T {
        guard let value else {
            XCTFail("Expected value to be present", file: file, line: line)
            fatalError("Missing test value")
        }
        return value
    }
}

final class CourtTrackingEngineTests: XCTestCase {
    private let homography = CourtHomography(
        courtToPixel: simd_double3x3(columns: (
            SIMD3<Double>(100, 0, 0),
            SIMD3<Double>(0, 100, 0),
            SIMD3<Double>(0, 0, 1)
        ))
    )

    func testReturnsLastSnapshotWhenCadenceSkipsFrame() async {
        let engine = CourtTrackingEngine()
        let fit = CourtCalibrationFit(
            homography: homography,
            inliers: [],
            reprojectionErrorPx: 0,
            quality: .full
        )

        _ = await engine.process(
            detections: [detection(at: SIMD2(1.4, 6.0)), detection(at: SIMD2(5.1, 6.0))],
            time: 0,
            calibration: fit
        )
        let seeded = await engine.process(
            detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(5.0, 6.0))],
            time: 0.2,
            calibration: fit
        )
        let held = await engine.process(detections: [], time: 0.25, calibration: fit)

        XCTAssertEqual(seeded?.players.map(\.slot), [.player1, .player2])
        XCTAssertEqual(held?.players.map(\.slot), seeded?.players.map(\.slot))
    }

    private func detection(at courtMeters: SIMD2<Double>) -> CourtPlayerDetection {
        let pixel = homography.pixel(forCourtMeters: courtMeters)
        return CourtPlayerDetection(
            id: UUID().uuidString,
            label: "P",
            pixelRect: CGRect(x: pixel.x - 20, y: pixel.y - 120, width: 40, height: 120),
            footpoint: pixel,
            confidence: 0.85
        )
    }
}
