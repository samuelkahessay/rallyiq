import XCTest
@testable import RallyIQ

@MainActor
final class SignalConceptRulesValidationTests: XCTestCase {
    func testRulesResolveToConcepts() throws {
        let bundle = Bundle(for: ConceptResolver.self)
        let rules = try SignalConceptRules.load(bundle: bundle)
        let resolver = ConceptResolver(bundle: bundle)
        XCTAssertEqual(Set(rules.keys), ["returnToT", "tControl"])   // every in-scope court signal has a rule
        for (_, rule) in rules {
            let resolved = resolver.resolve(rule.primaryConceptID)
            XCTAssertNotNil(resolved, "primary concept \(rule.primaryConceptID) must exist")
            XCTAssertEqual(rule.unit, rule.signalId == "returnToT" ? "seconds" : "fraction")
        }
    }
}
