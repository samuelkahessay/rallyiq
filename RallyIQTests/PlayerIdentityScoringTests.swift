import simd
import XCTest
@testable import RallyIQ

final class PlayerIdentityScoringTests: XCTestCase {
    func testSlotsThatKeepTheirPlayersScoreNoSwaps() {
        let ticks = (0..<4).map { tick($0, p1: SIMD2(1, 6), p2: SIMD2(5, 6)) }
        let labels = Dictionary(uniqueKeysWithValues: (0..<4).map { ($0, both(a: SIMD2(1.1, 6), b: SIMD2(5, 6.1))) })

        let score = PlayerIdentityScorer.score(ticks: ticks, labels: labels, tickSeconds: 0.18)

        XCTAssertEqual(score.swaps, 0)
        XCTAssertEqual(score.missingFrames, 0)
        XCTAssertEqual(score.labeledFrames, 4)
    }

    func testSlotsExchangingPlayersCountOneSwapAndSwappingBackCountsAnother() {
        let ticks = [
            tick(0, p1: SIMD2(1, 6), p2: SIMD2(5, 6)),
            tick(1, p1: SIMD2(5, 6), p2: SIMD2(1, 6), uncertain: true),
            tick(2, p1: SIMD2(1, 6), p2: SIMD2(5, 6))
        ]
        let labels = [0: both(a: SIMD2(1, 6), b: SIMD2(5, 6)), 1: both(a: SIMD2(1, 6), b: SIMD2(5, 6)), 2: both(a: SIMD2(1, 6), b: SIMD2(5, 6))]

        let score = PlayerIdentityScorer.score(ticks: ticks, labels: labels, tickSeconds: 0.18)

        XCTAssertEqual(score.swaps, 2)
        XCTAssertEqual(score.swapFrameIndices, [1, 2])
        XCTAssertEqual(score.flaggedSwaps, 1)
        XCTAssertEqual(score.uncertainTicks, 1)
    }

    func testALabeledPlayerWithNoSlotNearbyIsMissing() {
        let ticks = [tick(0, p1: SIMD2(1, 6), p2: nil), tick(1, p1: SIMD2(1, 6), p2: SIMD2(3, 9))]
        let labels = [0: both(a: SIMD2(1, 6), b: SIMD2(5, 6)), 1: both(a: SIMD2(1, 6), b: SIMD2(5, 6))]

        let score = PlayerIdentityScorer.score(ticks: ticks, labels: labels, tickSeconds: 0.18)

        XCTAssertEqual(score.missingFrames, 2)
        XCTAssertEqual(score.swaps, 0)
    }

    func testALostSlotReseededOnTheOtherPlayerCountsAsASwap() {
        let ticks = [
            tick(0, p1: SIMD2(1, 6), p2: SIMD2(5, 6)),
            tick(1, p1: SIMD2(1, 6), p2: nil),
            tick(2, p1: SIMD2(5, 6), p2: SIMD2(1, 6))
        ]
        let labels = [0: both(a: SIMD2(1, 6), b: SIMD2(5, 6)), 2: both(a: SIMD2(1, 6), b: SIMD2(5, 6))]

        let score = PlayerIdentityScorer.score(ticks: ticks, labels: labels, tickSeconds: 0.18)

        XCTAssertEqual(score.swaps, 1)
        XCTAssertEqual(score.swapsPerMinute, 1 / (3 * 0.18 / 60), accuracy: 1e-9)
    }

    func testACoastingSlotNearTheOtherPlayerIsNotASwapButStillCountsAsPresent() {
        // Slot 1 follows A. A hides behind B, slot 1 coasts where A was last seen, and B walks
        // past that position while slot 2 has lost B.
        let ticks = [
            tick(0, p1: SIMD2(2, 6), p2: SIMD2(4, 6)),
            tick(1, p1: SIMD2(2, 6), p2: nil, coasting: [.player1]),
            tick(2, p1: SIMD2(2, 6), p2: SIMD2(4, 6))
        ]
        let labels = [
            0: both(a: SIMD2(2, 6), b: SIMD2(4, 6)),
            1: [IdentityLabel(identity: .b, positionM: SIMD2(2.5, 6))],
            2: both(a: SIMD2(2, 6), b: SIMD2(4, 6))
        ]

        let score = PlayerIdentityScorer.score(ticks: ticks, labels: labels, tickSeconds: 0.18)

        XCTAssertEqual(score.swaps, 0)
        XCTAssertEqual(score.missingFrames, 0)
    }

    private func tick(
        _ index: Int,
        p1: SIMD2<Double>?,
        p2: SIMD2<Double>?,
        uncertain: Bool = false,
        coasting: Set<CourtPlayerSlot> = []
    ) -> IdentityReplayTick {
        var slots: [CourtPlayerSlot: SIMD2<Double>] = [:]
        slots[.player1] = p1
        slots[.player2] = p2
        return IdentityReplayTick(index: index, slots: slots, coasting: coasting, identityUncertain: uncertain)
    }

    private func both(a: SIMD2<Double>, b: SIMD2<Double>) -> [IdentityLabel] {
        [IdentityLabel(identity: .a, positionM: a), IdentityLabel(identity: .b, positionM: b)]
    }
}
