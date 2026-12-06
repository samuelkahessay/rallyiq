import Foundation

enum CourtSignalExtractor {
    /// V1 confidence from the FINAL captured calibration health (per-frame fraction is a later refinement).
    static func confidence(from calibration: CalibrationHealth, coasting: Bool) -> Double {
        if coasting { return 0.0 }
        switch calibration {
        case .locked(.full), .rechecking(.full): return 1.0
        case .locked(.degraded), .rechecking(.degraded): return 0.5
        default: return 0.0
        }
    }

    static func readings(from report: CourtReviewReport, playerSlot: CourtPlayerSlot, confidence: Double) -> [SignalReading] {
        guard let p = report.players.first(where: { $0.slot == playerSlot }) else { return [] }
        var out: [SignalReading] = []
        if let rt = p.averageReturnToTSeconds, p.returnToTCount > 0 {
            out.append(SignalReading(signalId: "returnToT", value: rt, unit: "seconds", family: .court, confidence: confidence, source: .onDevice))
        }
        out.append(SignalReading(signalId: "tControl", value: p.tControlShare, unit: "fraction", family: .court, confidence: confidence, source: .onDevice))
        return out
    }
}
