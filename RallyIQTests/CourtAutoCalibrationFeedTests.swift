import CoreGraphics
import simd
import XCTest
@testable import RallyIQ

final class CourtAutoCalibrationFeedTests: XCTestCase {
    private let sourceSize = CGSize(width: 1920, height: 1080)
    private let homography = simd_double3x3(columns: (
        SIMD3<Double>(175, 10, 0),
        SIMD3<Double>(5, 80, 0.012),
        SIMD3<Double>(600, 300, 1)
    ))

    func testFeedPublishesDebugLineAndLockedFit() async {
        let detector = FakeCourtKeypointDetector(returning: observation(using: homography))
        let feed = CourtAutoCalibrationFeed(
            detector: detector,
            modelAvailable: true,
            configuration: .init(warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100)
        )
        let pixelBuffer = makeTestPixelBuffer(width: Int(sourceSize.width), height: Int(sourceSize.height))

        _ = await feed.process(pixelBuffer: pixelBuffer, time: 0, sourceSize: sourceSize)
        let output = await feed.process(pixelBuffer: pixelBuffer, time: 0.1, sourceSize: sourceSize)

        XCTAssertEqual(output.fit?.quality, .full)
        XCTAssertFalse(output.isRecheckingHeldFit)
        XCTAssertTrue(output.debugLine.contains("model:ON"))
        XCTAssertTrue(output.debugLine.contains("1920x1080"))
        XCTAssertTrue(output.debugLine.contains("LOCK(full)"))
        let callCount = await detector.callCount
        XCTAssertEqual(callCount, 2)
    }

    func testFeedFlagsHeldFitDuringRecheck() async {
        // Lock, then jump past the re-check interval with a detector that now finds nothing
        // (occlusion): the output still carries the held fit (the overlay must not flicker) but
        // flags it as rechecking so tracking consumers pause instead of trusting a fit they can no
        // longer verify.
        let detector = FakeCourtKeypointDetector(queue: [observation(using: homography)])
        let feed = CourtAutoCalibrationFeed(
            detector: detector,
            modelAvailable: true,
            configuration: .init(
                warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0, recheckWarmupFrames: 1
            )
        )
        let pixelBuffer = makeTestPixelBuffer(width: Int(sourceSize.width), height: Int(sourceSize.height))

        let locked = await feed.process(pixelBuffer: pixelBuffer, time: 0, sourceSize: sourceSize)
        XCTAssertEqual(locked.fit?.quality, .full)
        XCTAssertFalse(locked.isRecheckingHeldFit)

        let rechecking = await feed.process(pixelBuffer: pixelBuffer, time: 1.5, sourceSize: sourceSize)
        XCTAssertEqual(rechecking.fit?.homography, locked.fit?.homography, "held fit stays drawable")
        XCTAssertTrue(rechecking.isRecheckingHeldFit)
        XCTAssertTrue(rechecking.debugLine.contains("RECHECK(full)"))
    }

    private func observation(using h: simd_double3x3) -> CourtKeypointObservation {
        var keypoints: [CalibrationLandmark: CourtKeypoint] = [:]
        for landmark in VisionCourtKeypointDetector.landmarkOrder {
            guard let court = SquashCourtGeometry.courtMeters(for: landmark) else { continue }
            let pixel = project(SIMD2(Double(court.x), Double(court.y)), using: h)
            keypoints[landmark] = CourtKeypoint(
                position: PlanarVector(
                    x: pixel.x / Double(sourceSize.width),
                    y: pixel.y / Double(sourceSize.height)
                ),
                confidence: 0.95
            )
        }
        return CourtKeypointObservation(keypoints: keypoints)
    }

    private func project(_ court: SIMD2<Double>, using h: simd_double3x3) -> CourtPoint {
        let v = h * SIMD3<Double>(court.x, court.y, 1)
        return CourtPoint(x: v.x / v.z, y: v.y / v.z)
    }
}
