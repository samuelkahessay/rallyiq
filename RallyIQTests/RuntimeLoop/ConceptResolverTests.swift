import XCTest
@testable import RallyIQ

@MainActor
final class ConceptResolverTests: XCTestCase {
    private var resolver: ConceptResolver { ConceptResolver(bundle: Bundle(for: ConceptResolver.self)) }
    func testResolvesHeadConcept() {
        let r = resolver.resolve("return-through-the-middle")
        XCTAssertNotNil(r)
        XCTAssertEqual(r!.concept.id, "return-through-the-middle")
    }
    func testUnknownIdReturnsNil() {
        XCTAssertNil(resolver.resolve("no-such-concept"))
    }
}
