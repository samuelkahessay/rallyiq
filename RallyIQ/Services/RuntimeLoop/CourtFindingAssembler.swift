import Foundation

@MainActor
struct CourtFindingAssembler {
    let resolver: ConceptResolver
    let rules: [String: SignalConceptRule]
    var ranker = FindingRanker()

    func findings(for report: CourtReviewReport, playerSlot: CourtPlayerSlot,
                calibration: CalibrationHealth, coasting: Bool) -> [Finding] {
        let confidence = CourtSignalExtractor.confidence(from: calibration, coasting: coasting)
        let readings = CourtSignalExtractor.readings(from: report, playerSlot: playerSlot, confidence: confidence)
        return ranker.rank(readings: readings, rules: rules)
            .filter { resolver.resolve($0.conceptID) != nil }   // never surface an unresolvable finding
    }
}
