import XCTest
@testable import RallyIQ

final class RuntimeLoopModelsTests: XCTestCase {
    func testRuleDecodesSnakeCaseJSON() throws {
        let json = """
        [{"signal_id":"returnToT","family":"court",
          "benchmark":{"good":1.2,"tolerance":0.8,"direction":"lower"},
          "unit":"seconds","primary_concept_id":"recover-through-middle-not-back",
          "alternate_concept_ids":[],"weight":1.0}]
        """.data(using: .utf8)!
        let rules = try JSONDecoder().decode([SignalConceptRule].self, from: json)
        XCTAssertEqual(rules.first?.signalId, "returnToT")
        XCTAssertEqual(rules.first?.primaryConceptID, "recover-through-middle-not-back")
        XCTAssertEqual(rules.first?.benchmark.direction, .lower)
    }
    func testFindingRoundTrips() throws {
        let f = Finding(
            reading: SignalReading(signalId: "tControl", value: 0.3, unit: "fraction", family: .court, confidence: 1.0, source: .onDevice),
            benchmark: Benchmark(good: 0.5, tolerance: 0.3, direction: .higher, goodHigh: nil),
            severity: 0.66, rankScore: 0.66, conceptID: "win-the-t-before-winning-rally")
        let data = try JSONEncoder().encode(f)
        XCTAssertEqual(try JSONDecoder().decode(Finding.self, from: data), f)
    }
}
