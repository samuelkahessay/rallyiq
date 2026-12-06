import AVFoundation
import CoreGraphics
import XCTest
@testable import RallyIQ

final class CalibrationDraftTests: XCTestCase {
    func testDraftUsesCalibrationRulesAndRequiresPlayerPoints() {
        var draft = CalibrationDraft(calibrationFrameNumber: 1_482, calibrationTimestampMs: 49_400)

        for (index, landmark) in CalibrationLandmark.allCases.prefix(8).enumerated() {
            draft.setPoint(CourtPoint(x: Double(index * 10), y: Double(index * 20)), for: landmark)
        }

        XCTAssertEqual(CalibrationLandmark.allCases.map(\.rawValue), CalibrationData.landmarkNames)
        XCTAssertEqual(CalibrationDraft.minimumVisibleLandmarks, 8)
        XCTAssertEqual(CalibrationDraft.maximumSkippedLandmarks, 2)
        XCTAssertEqual(CalibrationDraft.maximumReprojectionErrorPx, 80)
        XCTAssertEqual(draft.visibleLandmarkCount, 8)
        XCTAssertEqual(draft.skippedLandmarkCount, 2)
        XCTAssertFalse(draft.isReadyForFit)

        draft.player1InitialPx = CourtPoint(x: 420, y: 610)
        XCTAssertFalse(draft.isReadyForFit)

        draft.player2InitialPx = CourtPoint(x: 720, y: 620)
        XCTAssertTrue(draft.isReadyForFit)

        draft.skipLandmark(.frontLeft)
        XCTAssertEqual(draft.visibleLandmarkCount, 7)
        XCTAssertEqual(draft.skippedLandmarkCount, 3)
        XCTAssertFalse(draft.isReadyForFit)
    }

    func testDraftAllowsPlayerPointsOnlyWithQualityTiers() throws {
        var draft = CalibrationDraft(calibrationFrameNumber: 271, calibrationTimestampMs: 9_033)
        draft.player1InitialPx = CourtPoint(x: 390, y: 740)
        draft.player2InitialPx = CourtPoint(x: 820, y: 735)

        for (index, landmark) in CalibrationLandmark.allCases.prefix(6).enumerated() {
            draft.setPoint(CourtPoint(x: Double(index), y: Double(index + 1)), for: landmark)
        }

        XCTAssertFalse(draft.isReadyForFit)
        XCTAssertTrue(draft.hasPlayerPoints)
        XCTAssertEqual(draft.calibrationQuality, .degraded)

        for landmark in CalibrationLandmark.allCases.dropFirst(3) {
            draft.skipLandmark(landmark)
        }

        XCTAssertTrue(draft.hasPlayerPoints)
        XCTAssertEqual(draft.visibleLandmarkCount, 3)
        XCTAssertEqual(draft.calibrationQuality, .insufficient)
    }

    func testDraftDecodesLegacyPersistedJSONWithoutIdentityFields() throws {
        let json = Data(
            #"""
            {
              "landmarksPx": {
                "front_left": [0.0, 1.0],
                "front_right": [10.0, 1.0],
                "service_center_rear": [5.0, 10.0],
                "service_left_rear": [2.0, 10.0],
                "service_right_rear": [8.0, 10.0],
                "short_left_outer": [2.0, 5.0],
                "short_left_wall": [0.0, 5.0],
                "short_right_outer": [8.0, 5.0],
                "short_right_wall": null,
                "t_point": null
              },
              "player1InitialPx": [420.0, 720.0],
              "player2InitialPx": [780.0, 710.0],
              "calibrationFrameNumber": 300,
              "calibrationTimestampMs": 10000
            }
            """#.utf8
        )

        let draft = try JSONDecoder().decode(CalibrationDraft.self, from: json)

        XCTAssertEqual(draft.player1DisplayName, "Player 1")
        XCTAssertEqual(draft.player2DisplayName, "Player 2")
        XCTAssertEqual(draft.userPlayerID, .player1)
        XCTAssertEqual(draft.calibrationSource, .manualTap)
        XCTAssertEqual(draft.visibleLandmarkCount, 8)
        XCTAssertEqual(draft.calibrationFrameNumber, 300)
    }

    private func makeSyntheticFit() -> CourtCalibrationFit {
        // 6 landmarks at pixel = meters * 100 — an exact homography the solver recovers.
        let landmarks: [CalibrationLandmark] = [
            .frontLeft, .frontRight, .shortLeftWall, .shortRightWall, .tPoint, .serviceCenterRear
        ]
        var landmarksPx: [CalibrationLandmark: CourtPoint] = [:]
        for landmark in landmarks {
            guard let meters = SquashCourtGeometry.courtMeters(for: landmark) else { continue }
            landmarksPx[landmark] = CourtPoint(x: Double(meters.x) * 100, y: Double(meters.y) * 100)
        }
        guard let fit = CourtHomographySolver.fit(landmarksPx: landmarksPx) else {
            fatalError("synthetic homography must fit")
        }
        return fit
    }

    func testSeedAutoDetectedLandmarksFillsInliersAndTagsSource() {
        var draft = CalibrationDraft()
        let fit = makeSyntheticFit()

        draft.seedAutoDetectedLandmarks(from: fit)

        XCTAssertEqual(draft.calibrationSource, .autoDetected)
        XCTAssertEqual(draft.visibleLandmarkCount, fit.inliers.count)
        for landmark in fit.inliers {
            guard let meters = SquashCourtGeometry.courtMeters(for: landmark),
                  let point = draft.point(for: landmark) else {
                return XCTFail("missing seeded point for \(landmark)")
            }
            XCTAssertEqual(point.x, Double(meters.x) * 100, accuracy: 1.0)
            XCTAssertEqual(point.y, Double(meters.y) * 100, accuracy: 1.0)
        }
    }

    func testSeedAutoDetectedLandmarksDoesNotOverwriteManualPoints() {
        var draft = CalibrationDraft()
        let manualPoint = CourtPoint(x: 42, y: 43)
        draft.setPoint(manualPoint, for: .tPoint)

        draft.seedAutoDetectedLandmarks(from: makeSyntheticFit())

        XCTAssertEqual(draft.point(for: .tPoint), manualPoint)
    }
}

final class LivePlayerOverlayProjectionTests: XCTestCase {
    func testFittedRectPreservesVideoAspectRatioInsideSquareContainer() {
        let rect = LiveOverlayProjection.fittedRect(
            for: CGSize(width: 1920, height: 1080),
            in: CGSize(width: 1000, height: 1000)
        )

        XCTAssertEqual(rect.minX, 0, accuracy: 0.001)
        XCTAssertEqual(rect.minY, 218.75, accuracy: 0.001)
        XCTAssertEqual(rect.width, 1000, accuracy: 0.001)
        XCTAssertEqual(rect.height, 562.5, accuracy: 0.001)
    }

    func testVisionBoundingBoxConvertsFromLowerLeftToVideoPixels() {
        let pixelRect = LiveOverlayProjection.pixelRect(
            fromVisionBoundingBox: CGRect(x: 0.25, y: 0.10, width: 0.50, height: 0.30),
            sourceSize: CGSize(width: 1920, height: 1080)
        )

        XCTAssertEqual(pixelRect.minX, 480, accuracy: 0.001)
        XCTAssertEqual(pixelRect.minY, 648, accuracy: 0.001)
        XCTAssertEqual(pixelRect.width, 960, accuracy: 0.001)
        XCTAssertEqual(pixelRect.height, 324, accuracy: 0.001)
    }

    func testVideoPixelRectProjectsIntoLetterboxedPreviewRect() {
        let videoRect = CGRect(x: 0, y: 218.75, width: 1000, height: 562.5)
        let projected = LiveOverlayProjection.viewRect(
            forPixelRect: CGRect(x: 480, y: 648, width: 960, height: 324),
            sourceSize: CGSize(width: 1920, height: 1080),
            in: videoRect
        )

        XCTAssertEqual(projected.minX, 250, accuracy: 0.001)
        XCTAssertEqual(projected.minY, 556.25, accuracy: 0.001)
        XCTAssertEqual(projected.width, 500, accuracy: 0.001)
        XCTAssertEqual(projected.height, 168.75, accuracy: 0.001)
    }
}
