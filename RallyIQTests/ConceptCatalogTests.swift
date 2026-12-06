import XCTest
@testable import RallyIQ

final class ConceptCatalogTests: XCTestCase {
    func testAllBundledConceptsDecode() throws {
        let bundle = Bundle(for: Self.self)
        let url = try XCTUnwrap(
            bundle.url(forResource: "coaching_concepts", withExtension: "json"),
            "coaching_concepts.json should be bundled with the test target"
        )
        let data = try Data(contentsOf: url)
        let concepts = try JSONDecoder().decode([Concept].self, from: data)

        XCTAssertGreaterThanOrEqual(concepts.count, 2, "the v1 library ships the two court-signal concepts")
        XCTAssertEqual(Set(concepts.map(\.id)).count, concepts.count, "concept ids must be unique")
    }
}
