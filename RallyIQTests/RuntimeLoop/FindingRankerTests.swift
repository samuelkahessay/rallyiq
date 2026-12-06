import XCTest
@testable import RallyIQ

final class FindingRankerTests: XCTestCase {
    private func rule(_ id: String, _ concept: String, weight: Double = 1) -> SignalConceptRule {
        SignalConceptRule(signalId: id, family: .court,
            benchmark: Benchmark(good: 1.0, tolerance: 1.0, direction: .lower, goodHigh: nil),
            unit: "seconds", primaryConceptID: concept, alternateConceptIDs: [], weight: weight)
    }
    private func reading(_ id: String, _ v: Double, _ c: Double) -> SignalReading {
        SignalReading(signalId: id, value: v, unit: "seconds", family: .court, confidence: c, source: .onDevice)
    }
    func testGatesLowConfidenceAndGoodValues() {
        let rules = ["a": rule("a", "concept-a")]
        let out = FindingRanker().rank(
            readings: [reading("a", 2.0, 0.4),   // gated: confidence < 0.5
                       reading("a", 0.5, 1.0)],  // severity 0 (better than good)
            rules: rules)
        XCTAssertTrue(out.isEmpty)
    }
    func testRanksDedupsAndCaps() {
        let rules = ["a": rule("a", "concept-a", weight: 1), "b": rule("b", "concept-b", weight: 2)]
        let out = FindingRanker(confidenceFloor: 0.5, cap: 3).rank(
            readings: [reading("a", 2.0, 1.0),   // sev 1 * w1 * c1 = 1.0
                       reading("b", 2.0, 1.0),   // sev 1 * w2 * c1 = 2.0
                       reading("a", 3.0, 1.0)],  // same concept-a; sev1*1*1=1.0 -> dedup keeps one
            rules: rules)
        XCTAssertEqual(out.map(\.conceptID), ["concept-b", "concept-a"])
        XCTAssertEqual(out.count, 2)
    }
}
