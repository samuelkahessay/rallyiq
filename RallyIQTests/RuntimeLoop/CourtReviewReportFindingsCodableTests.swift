import XCTest
@testable import RallyIQ

final class CourtReviewReportFindingsCodableTests: XCTestCase {
    // A report persisted before `findings` existed must still decode (findings defaults to []).
    func testDecodesLegacyJSONWithoutFindingsKey() throws {
        let current = CourtReviewReport(recordedAt: Date(timeIntervalSinceReferenceDate: 0),
                                        durationSeconds: 5, players: [], cues: [])
        var obj = try JSONSerialization.jsonObject(with: JSONEncoder().encode(current)) as! [String: Any]
        obj.removeValue(forKey: "faults")                   // simulate a pre-findings persisted file
        let legacy = try JSONSerialization.data(withJSONObject: obj)
        let decoded = try JSONDecoder().decode(CourtReviewReport.self, from: legacy)
        XCTAssertEqual(decoded.findings, [])
    }
    func testRoundTripsWithFindings() throws {
        let finding = Finding(
            reading: SignalReading(signalId: "tControl", value: 0.2, unit: "fraction",
                                   family: .court, confidence: 1.0, source: .onDevice),
            benchmark: Benchmark(good: 0.5, tolerance: 0.3, direction: .higher, goodHigh: nil),
            severity: 1.0, rankScore: 1.0, conceptID: "control-the-t")
        let report = CourtReviewReport(recordedAt: Date(timeIntervalSinceReferenceDate: 0),
                                       durationSeconds: 10, players: [], cues: [], findings: [finding])
        let data = try JSONEncoder().encode(report)
        XCTAssertEqual(try JSONDecoder().decode(CourtReviewReport.self, from: data), report)
    }

    // Reports saved by earlier builds store Findings under "faults"; they must still load.
    func testDecodesFindingsSavedUnderFaultsKey() throws {
        let json = """
        {"recordedAt": 0, "durationSeconds": 10, "players": [], "cues": [],
         "faults": [{"reading": {"signalId": "tControl", "value": 0.2, "unit": "fraction",
                                 "family": "court", "confidence": 1, "source": "onDevice"},
                     "benchmark": {"good": 0.5, "tolerance": 0.3, "direction": "higher"},
                     "severity": 1, "rankScore": 1, "conceptID": "control-the-t"}]}
        """
        let decoded = try JSONDecoder().decode(CourtReviewReport.self, from: Data(json.utf8))
        XCTAssertEqual(decoded.findings.map(\.conceptID), ["control-the-t"])
    }
}
