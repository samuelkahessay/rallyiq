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

    // Seen on a recorded match: two Players stand a metre apart, the detector loses one long enough
    // for its slot to expire, then loses the other and finds the first again. The survivor's Player
    // stood still, so the detection a metre away is the lost Player back where they were last seen,
    // not the survivor moving onto them.
    func testLostPlayerReappearingWhereLastSeenIsNotTakenByTheSurvivor() {
        var tracker = CourtPlayerTracker()
        _ = tracker.update(detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(2.5, 6.0))], time: 0, homography: homography)
        _ = tracker.update(detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(2.5, 6.0))], time: 0.2, homography: homography)
        for time in stride(from: 0.4, through: 1.6, by: 0.2) {
            _ = tracker.update(detections: [detection(at: SIMD2(2.5, 6.0))], time: time, homography: homography)
        }

        let returning = tracker.update(detections: [detection(at: SIMD2(1.55, 6.0))], time: 1.8, homography: homography)
        let readopted = tracker.update(detections: [detection(at: SIMD2(1.55, 6.0))], time: 2.0, homography: homography)

        let survivor = tryUnwrap(returning.players.first { $0.slot == .player2 })
        XCTAssertEqual(survivor.courtPositionM.x, 2.5, accuracy: 0.05)
        XCTAssertTrue(survivor.isCoasting)
        let player1 = tryUnwrap(readopted.players.first { $0.slot == .player1 })
        XCTAssertEqual(player1.courtPositionM.x, 1.55, accuracy: 0.001)
        XCTAssertTrue(readopted.diagnostics.identityUncertain)
        XCTAssertEqual(tryUnwrap(readopted.players.first { $0.slot == .player2 }).courtPositionM.x, 2.5, accuracy: 0.05)
    }

    // The same scene, but the detection lands halfway between the survivor and where the lost Player
    // was last seen. Either Player could have made it, so the survivor keeps it as before, flagged.
    func testDetectionAsNearTheLostPlayerAsTheSurvivorIsAnIdentityGuess() {
        var tracker = CourtPlayerTracker()
        _ = tracker.update(detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(2.5, 6.0))], time: 0, homography: homography)
        _ = tracker.update(detections: [detection(at: SIMD2(1.5, 6.0)), detection(at: SIMD2(2.5, 6.0))], time: 0.2, homography: homography)
        var beforeLoss = CourtTrackingSnapshot?.none
        for time in stride(from: 0.4, through: 1.6, by: 0.2) {
            beforeLoss = tracker.update(detections: [detection(at: SIMD2(2.5, 6.0))], time: time, homography: homography)
        }

        let halfway = tracker.update(detections: [detection(at: SIMD2(2.0, 6.0))], time: 1.8, homography: homography)

        XCTAssertFalse(tryUnwrap(beforeLoss).diagnostics.identityUncertain)
        XCTAssertEqual(tryUnwrap(halfway.players.first { $0.slot == .player2 }).courtPositionM.x, 2.0, accuracy: 0.001)
        XCTAssertTrue(halfway.diagnostics.identityUncertain)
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

/// Identity across crossings, occlusion and re-entry: where position alone is ambiguous the
/// tracker uses each Player's clothing-colour signature.
final class CourtPlayerTrackerAppearanceTests: XCTestCase {
    private let homography = CourtHomography(
        courtToPixel: simd_double3x3(columns: (
            SIMD3<Double>(100, 0, 0),
            SIMD3<Double>(0, 100, 0),
            SIMD3<Double>(0, 0, 1)
        ))
    )

    private let reference = FrameColorReference(samples: [
        AppearanceColorSample(red: 0.78, green: 0.76, blue: 0.72),
        AppearanceColorSample(red: 0.55, green: 0.40, blue: 0.28)
    ])
    private lazy var redShirt = signature(
        shirt: AppearanceColorSample(red: 0.85, green: 0.12, blue: 0.12),
        shorts: AppearanceColorSample(red: 0.08, green: 0.08, blue: 0.30)
    )
    private lazy var blueShirt = signature(
        shirt: AppearanceColorSample(red: 0.12, green: 0.25, blue: 0.85),
        shorts: AppearanceColorSample(red: 0.92, green: 0.92, blue: 0.92)
    )

    // Two Players standing side by side swap sides in one tick, with no velocity to predict it.
    // Position alone pairs each track with the nearer detection, which is the other Player.
    func testPlayersExchangingSidesWhileAdjacentKeepTheirIdentity() {
        var tracker = trackerWithPlayersAdjacent(left: redShirt, right: blueShirt)

        let crossed = tracker.update(
            detections: [detection(at: SIMD2(2.7, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(3.3, 6.0), redOrBlue: redShirt)],
            time: 1.2,
            homography: homography
        )
        let apart = tracker.update(
            detections: [detection(at: SIMD2(2.0, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(4.0, 6.0), redOrBlue: redShirt)],
            time: 1.4,
            homography: homography
        )

        XCTAssertEqual(position(of: .player1, in: crossed).x, 3.3, accuracy: 0.001, "P1 wears red and is now on the right")
        XCTAssertEqual(position(of: .player2, in: crossed).x, 2.7, accuracy: 0.001)
        XCTAssertEqual(position(of: .player1, in: apart).x, 4.0, accuracy: 0.001)
        XCTAssertEqual(position(of: .player2, in: apart).x, 2.0, accuracy: 0.001)
    }

    // Player 2 steps across and hides Player 1 behind them: the one detection that remains is
    // Player 2, even though Player 1's last position is nearer to it.
    func testLoneDetectionGoesToTheLookalikeNotTheNearerTrack() {
        var tracker = trackerWithPlayers(left: (2.6, redShirt), right: (3.4, blueShirt))

        let occluded = tracker.update(
            detections: [detection(at: SIMD2(2.9, 6.0), redOrBlue: blueShirt)],
            time: 0.6,
            homography: homography
        )

        let player1 = tryUnwrap(occluded.players.first { $0.slot == .player1 })
        let player2 = tryUnwrap(occluded.players.first { $0.slot == .player2 })
        XCTAssertTrue(player1.isCoasting, "the hidden Player 1 must coast, not adopt Player 2's body")
        XCTAssertFalse(player2.isCoasting)
        XCTAssertEqual(player2.courtPositionM.x, 2.9, accuracy: 0.001)
    }

    // Both Players leave the frame long enough to lose their tracks, then return in the opposite
    // order. Seeding by court side alone would hand Player 1's slot to whoever is on the left.
    func testReseedAfterBothPlayersLeaveRestoresSlotsByAppearance() {
        var tracker = trackerWithPlayers(left: (1.5, redShirt), right: (5.0, blueShirt))
        _ = tracker.update(detections: [], time: 0.7, homography: homography)
        _ = tracker.update(detections: [], time: 1.2, homography: homography)
        _ = tracker.update(detections: [], time: 1.7, homography: homography)
        let first = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(5.0, 6.0), redOrBlue: redShirt)],
            time: 1.9,
            homography: homography
        )
        let reseeded = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(5.0, 6.0), redOrBlue: redShirt)],
            time: 2.1,
            homography: homography
        )

        XCTAssertTrue(first.players.isEmpty)
        XCTAssertEqual(position(of: .player1, in: reseeded).x, 5.0, accuracy: 0.001, "red-shirted P1 returns on the right")
        XCTAssertEqual(position(of: .player2, in: reseeded).x, 1.5, accuracy: 0.001)
        XCTAssertFalse(reseeded.diagnostics.identityUncertain, "appearance settled which Player is which")
    }

    // Appearance only breaks ties. Players well apart that keep moving smoothly keep their slots
    // even when the signatures claim otherwise.
    func testUnambiguousPositionBeatsAppearance() {
        var tracker = trackerWithPlayers(left: (1.5, redShirt), right: (5.0, blueShirt))

        let snapshot = tracker.update(
            detections: [detection(at: SIMD2(1.6, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(4.9, 6.0), redOrBlue: redShirt)],
            time: 0.4,
            homography: homography
        )

        XCTAssertEqual(position(of: .player1, in: snapshot).x, 1.6, accuracy: 0.001)
        XCTAssertEqual(position(of: .player2, in: snapshot).x, 4.9, accuracy: 0.001)
    }

    // Players dressed alike give appearance no weight, so the tracker must do exactly what it does
    // without signatures, swap included.
    func testSimilarClothingFallsBackToPositionOnlyBehaviour() {
        let sameShorts = AppearanceColorSample(red: 0.08, green: 0.08, blue: 0.30)
        let first = signature(shirt: AppearanceColorSample(red: 0.85, green: 0.12, blue: 0.12), shorts: sameShorts)
        let second = signature(shirt: AppearanceColorSample(red: 0.85, green: 0.16, blue: 0.12), shorts: sameShorts)
        XCTAssertLessThan(
            first.distance(to: second) ?? 1,
            PlayerAppearanceMemory.Configuration().minimumSeparation,
            "precondition: these Players dress alike"
        )
        var withAppearance = trackerWithPlayersAdjacent(left: first, right: second)
        var withoutAppearance = trackerWithPlayersAdjacent(left: nil, right: nil)

        for (time, left, right) in [(1.2, 2.7, 3.3), (1.4, 2.0, 4.0), (1.6, 1.9, 4.2)] {
            let a = withAppearance.update(
                detections: [detection(at: SIMD2(left, 6.0), redOrBlue: second), detection(at: SIMD2(right, 6.0), redOrBlue: first)],
                time: time,
                homography: homography
            )
            let b = withoutAppearance.update(
                detections: [detection(at: SIMD2(left, 6.0), redOrBlue: nil), detection(at: SIMD2(right, 6.0), redOrBlue: nil)],
                time: time,
                homography: homography
            )
            XCTAssertEqual(a.players, b.players, "tick \(time)")
            XCTAssertEqual(a.diagnostics, b.diagnostics, "tick \(time)")
        }
    }

    // Player 1 left and the lost track expired. Player 1 returns right beside Player 2 while Player 2
    // is not detected: position alone gives the returning body to Player 2's track.
    func testReturningPlayerIsNotAdoptedByTheSurvivorsTrack() {
        var tracker = trackerWithPlayers(left: (1.5, redShirt), right: (5.0, blueShirt))
        for time in [0.8, 1.2, 1.7] {
            _ = tracker.update(detections: [detection(at: SIMD2(5.0, 6.0), redOrBlue: blueShirt)], time: time, homography: homography)
        }

        let returning = tracker.update(
            detections: [detection(at: SIMD2(4.4, 6.0), redOrBlue: redShirt)],
            time: 1.9,
            homography: homography
        )
        let settled = tracker.update(
            detections: [detection(at: SIMD2(4.4, 6.0), redOrBlue: redShirt)],
            time: 2.1,
            homography: homography
        )

        let survivor = tryUnwrap(returning.players.first { $0.slot == .player2 })
        XCTAssertTrue(survivor.isCoasting, "the blue-shirted Player was not seen, so their track must coast")
        XCTAssertEqual(survivor.courtPositionM.x, 5.0, accuracy: 0.05)
        XCTAssertNil(returning.players.first { $0.slot == .player1 }, "re-adoption waits out the debounce")
        XCTAssertEqual(position(of: .player1, in: settled).x, 4.4, accuracy: 0.001, "the red-shirted Player gets Player 1's slot back")
        XCTAssertEqual(position(of: .player2, in: settled).x, 5.0, accuracy: 0.05)
    }

    func testResetForgetsAppearance() {
        var tracker = trackerWithPlayers(left: (1.5, redShirt), right: (5.0, blueShirt))
        tracker.reset()
        _ = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(5.0, 6.0), redOrBlue: redShirt)],
            time: 5.0,
            homography: homography
        )
        let seeded = tracker.update(
            detections: [detection(at: SIMD2(1.5, 6.0), redOrBlue: blueShirt), detection(at: SIMD2(5.0, 6.0), redOrBlue: redShirt)],
            time: 5.2,
            homography: homography
        )

        XCTAssertEqual(position(of: .player1, in: seeded).x, 1.5, accuracy: 0.001, "a new Session seeds by court side")
        XCTAssertFalse(seeded.diagnostics.identityUncertain)
    }

    // MARK: Helpers

    private func trackerWithPlayers(
        left: (x: Double, signature: PlayerAppearanceSignature?),
        right: (x: Double, signature: PlayerAppearanceSignature?)
    ) -> CourtPlayerTracker {
        var tracker = CourtPlayerTracker()
        for time in [0.0, 0.2, 0.4] {
            _ = tracker.update(
                detections: [detection(at: SIMD2(left.x, 6.0), redOrBlue: left.signature), detection(at: SIMD2(right.x, 6.0), redOrBlue: right.signature)],
                time: time,
                homography: homography
            )
        }
        return tracker
    }

    /// Players 0.2 m apart for several ticks: their boxes overlap and neither has any velocity.
    private func trackerWithPlayersAdjacent(
        left: PlayerAppearanceSignature?,
        right: PlayerAppearanceSignature?
    ) -> CourtPlayerTracker {
        var tracker = CourtPlayerTracker()
        // Apart first, so the references are learned from clean ticks, then together.
        for (time, leftX, rightX) in [(0.0, 2.0, 4.0), (0.2, 2.0, 4.0), (0.4, 2.0, 4.0), (0.6, 2.5, 3.5), (0.8, 2.9, 3.1), (1.0, 2.9, 3.1)] {
            _ = tracker.update(
                detections: [detection(at: SIMD2(leftX, 6.0), redOrBlue: left), detection(at: SIMD2(rightX, 6.0), redOrBlue: right)],
                time: time,
                homography: homography
            )
        }
        return tracker
    }

    private func position(of slot: CourtPlayerSlot, in snapshot: CourtTrackingSnapshot) -> SIMD2<Double> {
        guard let player = snapshot.players.first(where: { $0.slot == slot }) else {
            XCTFail("Expected \(slot) to be tracked")
            return .zero
        }
        return player.courtPositionM
    }

    private func signature(shirt: AppearanceColorSample, shorts: AppearanceColorSample) -> PlayerAppearanceSignature {
        PlayerAppearanceSignature(
            torsoSamples: Array(repeating: shirt, count: 100),
            legSamples: Array(repeating: shorts, count: 100),
            reference: reference
        )
    }

    private func detection(at courtMeters: SIMD2<Double>, redOrBlue appearance: PlayerAppearanceSignature?) -> CourtPlayerDetection {
        let pixel = homography.pixel(forCourtMeters: courtMeters)
        return CourtPlayerDetection(
            id: UUID().uuidString,
            label: "P",
            pixelRect: CGRect(x: pixel.x - 20, y: pixel.y - 120, width: 40, height: 120),
            footpoint: pixel,
            confidence: 0.85,
            appearance: appearance
        )
    }

    private func tryUnwrap<T>(_ value: T?, file: StaticString = #filePath, line: UInt = #line) -> T {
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
