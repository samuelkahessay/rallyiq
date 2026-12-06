import XCTest
@testable import RallyIQ

@MainActor
final class RuntimeLoopGoldenTests: XCTestCase {
    func testSlowReturnAndLowControlSurfaceConcepts() throws {
        let bundle = Bundle(for: ConceptResolver.self)
        let assembler = CourtFindingAssembler(resolver: ConceptResolver(bundle: bundle),
                                            rules: try SignalConceptRules.load(bundle: bundle))
        let p = CourtReviewPlayer(slot: .player1, displayName: "You", distanceM: 120,
                                  tControlShare: 0.15, averageReturnToTSeconds: 2.8, returnToTCount: 30)
        let report = CourtReviewReport(recordedAt: Date(), durationSeconds: 900, players: [p], cues: [], findings: [])
        let findings = assembler.findings(for: report, playerSlot: .player1, calibration: .locked(.full), coasting: false)
        // Both signals are maximally off, so FindingRanker breaks the tie by concept ID.
        XCTAssertEqual(findings.map(\.conceptID), ["control-the-t", "return-through-the-middle"])
        let resolver = ConceptResolver(bundle: bundle)
        XCTAssertTrue(findings.allSatisfy { resolver.resolve($0.conceptID) != nil })
    }
    func testGatedSessionSurfacesNothing() throws {
        let bundle = Bundle(for: ConceptResolver.self)
        let assembler = CourtFindingAssembler(resolver: ConceptResolver(bundle: bundle),
                                            rules: try SignalConceptRules.load(bundle: bundle))
        let p = CourtReviewPlayer(slot: .player1, displayName: "You", distanceM: 120,
                                  tControlShare: 0.15, averageReturnToTSeconds: 2.8, returnToTCount: 30)
        let report = CourtReviewReport(recordedAt: Date(), durationSeconds: 900, players: [p], cues: [], findings: [])
        XCTAssertTrue(assembler.findings(for: report, playerSlot: .player1, calibration: .none, coasting: false).isEmpty)
    }
}
