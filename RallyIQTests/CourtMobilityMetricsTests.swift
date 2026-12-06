import CoreGraphics
import simd
import XCTest
@testable import RallyIQ

final class CourtMobilityMetricsTests: XCTestCase {
    private let homography = CourtHomography(
        courtToPixel: simd_double3x3(columns: (
            SIMD3<Double>(100, 0, 0),
            SIMD3<Double>(0, 100, 0),
            SIMD3<Double>(0, 0, 1)
        ))
    )

    func testAccumulatesDistanceForTrackedMovementAndIgnoresCoasting() {
        var metrics = CourtMobilityAccumulator()

        metrics.update(with: snapshot(time: 0, players: [player(.player1, at: SIMD2(1, 1))]))
        metrics.update(with: snapshot(time: 1, players: [player(.player1, at: SIMD2(4, 5))]))
        metrics.update(with: snapshot(time: 2, players: [player(.player1, at: SIMD2(10, 10), isCoasting: true)]))

        let p1 = tryUnwrap(metrics.snapshot.player(.player1))
        XCTAssertEqual(p1.distanceM, 5, accuracy: 0.001)
        XCTAssertEqual(p1.validSampleCount, 2)
    }

    func testComputesTControlShareFromObservedTimeInsideOnePointFiveMeters() {
        var metrics = CourtMobilityAccumulator()
        let t = tPoint

        metrics.update(with: snapshot(time: 0, players: [player(.player1, at: t)]))
        metrics.update(with: snapshot(time: 1, players: [player(.player1, at: t + SIMD2<Double>(2.0, 0))]))
        metrics.update(with: snapshot(time: 3, players: [player(.player1, at: t + SIMD2<Double>(2.0, 0))]))

        let p1 = tryUnwrap(metrics.snapshot.player(.player1))
        XCTAssertEqual(p1.observedTimeSeconds, 3, accuracy: 0.001)
        XCTAssertEqual(p1.tControlSeconds, 1, accuracy: 0.001)
        XCTAssertEqual(p1.tControlShare, 1.0 / 3.0, accuracy: 0.001)
    }

    func testRecordsTimeToReturnToTAfterLeavingOneMeterRecoveryZone() {
        var metrics = CourtMobilityAccumulator()
        let t = tPoint

        metrics.update(with: snapshot(time: 0, players: [player(.player1, at: t)]))
        metrics.update(with: snapshot(time: 1, players: [player(.player1, at: t + SIMD2<Double>(1.4, 0))]))
        metrics.update(with: snapshot(time: 2, players: [player(.player1, at: t + SIMD2<Double>(2.0, 0))]))
        metrics.update(with: snapshot(time: 4, players: [player(.player1, at: t + SIMD2<Double>(0.5, 0))]))

        let p1 = tryUnwrap(metrics.snapshot.player(.player1))
        XCTAssertEqual(tryUnwrap(p1.latestReturnToTSeconds), 3, accuracy: 0.001)
        XCTAssertEqual(tryUnwrap(p1.averageReturnToTSeconds), 3, accuracy: 0.001)
        XCTAssertEqual(p1.returnToTCount, 1)
    }

    func testResetClearsAccumulatedMobility() {
        var metrics = CourtMobilityAccumulator()

        metrics.update(with: snapshot(time: 0, players: [player(.player1, at: SIMD2(1, 1))]))
        metrics.update(with: snapshot(time: 1, players: [player(.player1, at: SIMD2(2, 1))]))
        metrics.reset()

        XCTAssertNil(metrics.snapshot.player(.player1))
    }

    // After an occlusion (coasting) gap, the first real re-acquisition must re-baseline, not
    // integrate the whole gap — otherwise distance teleports and observed/T-control time back-fills
    // the blackout.
    func testReacquisitionAfterCoastingDoesNotTeleportDistanceOrBackfillTime() {
        var metrics = CourtMobilityAccumulator()
        metrics.update(with: snapshot(time: 0, players: [player(.player1, at: SIMD2(1, 1))]))
        metrics.update(with: snapshot(time: 1, players: [player(.player1, at: SIMD2(4, 5))])) // dist 5, obs 1
        // Occluded far away over a 3s gap (coasting → skipped).
        metrics.update(with: snapshot(time: 2, players: [player(.player1, at: SIMD2(10, 10), isCoasting: true)]))
        // Re-acquired far from the last real measurement, well after the gap.
        metrics.update(with: snapshot(time: 5, players: [player(.player1, at: SIMD2(10, 10))]))

        let p1 = tryUnwrap(metrics.snapshot.player(.player1))
        XCTAssertEqual(p1.distanceM, 5, accuracy: 0.001, "distance must not teleport across the occlusion")
        XCTAssertEqual(p1.observedTimeSeconds, 1, accuracy: 0.001, "observed time must not back-fill the blackout")
    }

    private var tPoint: SIMD2<Double> {
        SIMD2<Double>(
            Double(SquashCourtGeometry.tPointM.x),
            Double(SquashCourtGeometry.tPointM.y)
        )
    }

    private func snapshot(time: TimeInterval, players: [CourtTrackedPlayer]) -> CourtTrackingSnapshot {
        CourtTrackingSnapshot(
            time: time,
            homography: homography,
            calibrationQuality: .full,
            players: players,
            diagnostics: CourtTrackingDiagnostics()
        )
    }

    private func player(
        _ slot: CourtPlayerSlot,
        at position: SIMD2<Double>,
        isCoasting: Bool = false
    ) -> CourtTrackedPlayer {
        let pixel = homography.pixel(forCourtMeters: position)
        return CourtTrackedPlayer(
            slot: slot,
            courtPositionM: position,
            footpointPx: pixel,
            pixelRect: CGRect(x: pixel.x - 20, y: pixel.y - 120, width: 40, height: 120),
            confidence: 0.9,
            isCoasting: isCoasting,
            missedTicks: isCoasting ? 1 : 0,
            trailM: [position],
            tDistanceM: simd_length(position - tPoint)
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
