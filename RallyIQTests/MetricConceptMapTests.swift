import XCTest
@testable import RallyIQ

final class MetricConceptMapTests: XCTestCase {
    /// Every concept ID the coaching bridge emits must resolve against the bundled
    /// taxonomy — a dangling ID would render a dead link in the cue HUD.
    func testMobilityConceptIDsResolveAgainstBundledTaxonomy() throws {
        let concepts = try ConceptLoader.loadBundledConcepts()
        let ids = Set(concepts.map(\.id))
        XCTAssertTrue(ids.contains(MetricConceptMap.returnToT))
        XCTAssertTrue(ids.contains(MetricConceptMap.tControl))
    }

    func testMetricRouting() {
        XCTAssertEqual(MetricConceptMap.conceptID(forMobilityMetric: .returnToT), MetricConceptMap.returnToT)
        XCTAssertEqual(MetricConceptMap.conceptID(forMobilityMetric: .tControl), MetricConceptMap.tControl)
    }
}
