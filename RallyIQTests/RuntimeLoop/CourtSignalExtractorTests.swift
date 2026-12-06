import XCTest
@testable import RallyIQ

final class CourtSignalExtractorTests: XCTestCase {
    func testConfidenceFromCalibrationHealth() {
        XCTAssertEqual(CourtSignalExtractor.confidence(from: .locked(.full), coasting: false), 1.0)
        XCTAssertEqual(CourtSignalExtractor.confidence(from: .locked(.full), coasting: true), 0.0)
        XCTAssertEqual(CourtSignalExtractor.confidence(from: .locked(.degraded), coasting: false), 0.5)
        XCTAssertEqual(CourtSignalExtractor.confidence(from: .none, coasting: false), 0.0)
    }
    func testReadingsForPlayer() {
        let p = CourtReviewPlayer(slot: .player1, displayName: "You", distanceM: 100,
                                  tControlShare: 0.3, averageReturnToTSeconds: 1.8, returnToTCount: 12)
        let report = CourtReviewReport(recordedAt: Date(), durationSeconds: 600, players: [p], cues: [])
        let out = CourtSignalExtractor.readings(from: report, playerSlot: .player1, confidence: 1.0)
        XCTAssertEqual(Set(out.map(\.signalId)), ["returnToT", "tControl"])
        XCTAssertEqual(out.first { $0.signalId == "returnToT" }?.value, 1.8)
        XCTAssertEqual(out.first { $0.signalId == "tControl" }?.value, 0.3)
    }
}
