import XCTest
@testable import RallyIQ

final class ConceptTests: XCTestCase {
    func testBundledConceptsDecode() throws {
        let concepts = try ConceptLoader.loadBundledConcepts(bundle: Bundle(for: Self.self))

        XCTAssertGreaterThanOrEqual(concepts.count, 2)
        let tConcept = try XCTUnwrap(concepts.first { $0.id == "control-the-t" })
        XCTAssertEqual(tConcept.category, .positioning)
        XCTAssertEqual(tConcept.level, .foundation)
        XCTAssertTrue(tConcept.coreIdea.contains("T"))
        XCTAssertFalse(tConcept.whyItMatters.isEmpty)
        XCTAssertFalse(tConcept.whenToUse.isEmpty)
        XCTAssertFalse(tConcept.commonMistake.isEmpty)
        XCTAssertFalse(tConcept.courtExample.isEmpty)
        XCTAssertFalse(tConcept.oneCue.isEmpty)
    }

    func testConceptCategoriesAndLevelsUseStableWireValues() throws {
        XCTAssertEqual(ConceptCategory.allCases.map(\.rawValue), [
            "positioning",
            "length",
            "serve-return",
            "front-court",
            "pressure",
            "movement",
            "mental"
        ])
        XCTAssertEqual(ConceptLevel.allCases.map(\.rawValue), [
            "foundation",
            "intermediate",
            "advanced"
        ])

        let json = """
        {
          "id": "serve-return-sample",
          "title": "Serve Return Sample",
          "category": "serve-return",
          "level": "intermediate",
          "core_idea": "Return with a first-shot plan.",
          "why_it_matters": "A calm return stops the server from taking free time.",
          "when_to_use": ["When the serve is tight to the side wall"],
          "common_mistake": "Trying to win the rally on the return.",
          "court_example": "Lift deep, recover, then decide on the next ball.",
          "one_cue": "Return first, attack second."
        }
        """.data(using: .utf8)!

        let concept = try JSONDecoder().decode(Concept.self, from: json)

        XCTAssertEqual(concept.category, .serveReturn)
        XCTAssertEqual(concept.level, .intermediate)
    }
}
