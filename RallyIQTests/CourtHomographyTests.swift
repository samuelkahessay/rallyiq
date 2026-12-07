import XCTest
import simd
@testable import RallyIQ

final class CourtHomographyTests: XCTestCase {
    // A hand-written ground-truth court->pixel homography (a plausible behind-glass perspective).
    // Columns are (col0, col1, col2) so the matrix rows are [175,5,400],[10,80,200],[0,0.012,1].
    private let trueH = simd_double3x3(columns: (
        SIMD3<Double>(175, 10, 0),
        SIMD3<Double>(5, 80, 0.012),
        SIMD3<Double>(400, 200, 1)
    ))

    private func project(_ court: SIMD2<Double>) -> CourtPoint {
        let v = trueH * SIMD3<Double>(court.x, court.y, 1)
        return CourtPoint(x: v.x / v.z, y: v.y / v.z)
    }

    /// Deterministic ±~1 px pseudo-noise (seeded LCG) so the test is reproducible.
    private func makeNoise() -> () -> Double {
        var seed: UInt64 = 0x9E3779B97F4A7C15
        return {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Double(seed >> 33) / Double(1 << 31) - 1.0
        }
    }

    private func landmarkPixels(noise: (() -> Double)? = nil) -> [CalibrationLandmark: CourtPoint] {
        var out: [CalibrationLandmark: CourtPoint] = [:]
        for landmark in CalibrationLandmark.allCases {
            guard let meters = SquashCourtGeometry.courtMeters(for: landmark) else { continue }
            var px = project(SIMD2(Double(meters.x), Double(meters.y)))
            if let noise { px = CourtPoint(x: px.x + noise(), y: px.y + noise()) }
            out[landmark] = px
        }
        return out
    }

    func testRecoversHomographyFromCleanLandmarks() throws {
        let fit = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: landmarkPixels()))
        XCTAssertEqual(fit.quality, .full)
        XCTAssertEqual(fit.inliers.count, 10)
        XCTAssertLessThan(fit.reprojectionErrorPx, 0.001) // noiseless -> near-exact recovery
    }

    func testRecoversWithinNoise() throws {
        let fit = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: landmarkPixels(noise: makeNoise())))
        XCTAssertEqual(fit.quality, .full)
        XCTAssertLessThan(fit.reprojectionErrorPx, 3.0)
    }

    func testInverseRoundTrip() throws {
        let fit = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: landmarkPixels()))
        let t = try XCTUnwrap(SquashCourtGeometry.courtMeters(for: .tPoint))
        let tCourt = SIMD2(Double(t.x), Double(t.y))
        let back = fit.homography.courtMeters(forPixel: fit.homography.pixel(forCourtMeters: tCourt))
        XCTAssertEqual(back.x, tCourt.x, accuracy: 1e-6)
        XCTAssertEqual(back.y, tCourt.y, accuracy: 1e-6)
    }

    func testRejectsGrossOutlier() throws {
        var points = landmarkPixels()
        points[.tPoint] = CourtPoint(x: 50, y: 1050) // wildly wrong tap
        let fit = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: points))
        XCTAssertFalse(fit.inliers.contains(.tPoint)) // outlier dropped by greedy rejection
        XCTAssertLessThan(fit.reprojectionErrorPx, 3.0)
    }

    func testFewerThanFourLandmarksReturnsNil() {
        let kept = Set(CalibrationLandmark.allCases.prefix(3))
        let points = landmarkPixels().filter { kept.contains($0.key) }
        XCTAssertNil(CourtHomographySolver.fit(landmarksPx: points))
    }

    // MARK: - Absolute-geometry sanity

    func testGeometrySanityAcceptsRealPerspective() {
        // The genuine behind-glass perspective maps the court to a convex, single-horizon quad.
        XCTAssertTrue(CourtHomography(courtToPixel: trueH).projectsPlausibleCourt())
    }

    func testGeometrySanityAcceptsBackCornerBehindWideLensCamera() {
        // A 95° phone lens 0.15 m behind the back wall, turned toward a side wall: every landmark
        // is in view, but the back corner (0, 9.75) is behind the camera (negative w). The court is
        // real, so the check must judge only the part in front of the camera.
        let wideLens = simd_double3x3(columns: (
            SIMD3<Double>(103.664317, 15.791521, 0.018690965),
            SIMD3<Double>(-40.371803, -89.109298, -0.105470445),
            SIMD3<Double>(38.979546, 1003.009756, 1.0)
        ))
        let backCornerW = (wideLens * SIMD3<Double>(0, Double(SquashCourtGeometry.courtLengthM), 1)).z
        XCTAssertLessThan(backCornerW, 0)
        XCTAssertTrue(CourtHomography(courtToPixel: wideLens).projectsPlausibleCourt())
    }

    func testGeometrySanityRejectsHorizonCrossingFit() {
        // Same in-plane transform as trueH but with a strong negative perspective term: the far
        // court edge crosses the horizon (homogeneous w flips sign), i.e. the fit "swims up the
        // glass" — reprojection error can't catch it, this must.
        let horizonCrossing = simd_double3x3(columns: (
            SIMD3<Double>(175, 10, 0),
            SIMD3<Double>(5, 80, -0.2),
            SIMD3<Double>(400, 200, 1)
        ))
        XCTAssertFalse(CourtHomography(courtToPixel: horizonCrossing).projectsPlausibleCourt())
    }
}
