import Foundation

struct FindingRanker {
    var confidenceFloor: Double = 0.5
    var cap: Int = 3

    func rank(readings: [SignalReading], rules: [String: SignalConceptRule]) -> [Finding] {
        var candidates: [Finding] = []
        for r in readings {
            guard r.confidence >= confidenceFloor, let rule = rules[r.signalId] else { continue }
            let sev = DeviationScorer.severity(value: r.value, benchmark: rule.benchmark)
            guard sev > 0 else { continue }
            candidates.append(Finding(reading: r, benchmark: rule.benchmark, severity: sev,
                                          rankScore: sev * rule.weight * r.confidence,
                                          conceptID: rule.primaryConceptID))
        }
        var best: [String: Finding] = [:]
        for f in candidates where best[f.conceptID].map({ f.rankScore > $0.rankScore }) ?? true {
            best[f.conceptID] = f
        }
        return Array(best.values.sorted { lhs, rhs in
            lhs.rankScore != rhs.rankScore ? lhs.rankScore > rhs.rankScore : lhs.conceptID < rhs.conceptID
        }.prefix(cap))
    }
}
