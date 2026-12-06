import XCTest
@testable import RallyIQ

@MainActor
final class CourtFindingAssemblerTests: XCTestCase {
    func testHeadFindingRanksToConcept() throws {
        let rules = try SignalConceptRules.load(bundle: Bundle(for: ConceptResolver.self))
        let resolver = ConceptResolver(bundle: Bundle(for: ConceptResolver.self))
        let assembler = CourtFindingAssembler(resolver: resolver, rules: rules)
        let p = CourtReviewPlayer(slot: .player1, displayName: "You", distanceM: 100,
                                  tControlShare: 0.2, averageReturnToTSeconds: 3.0, returnToTCount: 20)
        let report = CourtReviewReport(recordedAt: Date(), durationSeconds: 600, players: [p], cues: [], findings: [])
        let findings = assembler.findings(for: report, playerSlot: .player1, calibration: .locked(.full), coasting: false)
        XCTAssertFalse(findings.isEmpty)
        // every surfaced finding must resolve to a concept
        for f in findings { XCTAssertNotNil(resolver.resolve(f.conceptID)) }
    }
}
