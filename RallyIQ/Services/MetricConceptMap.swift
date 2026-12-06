import Foundation

/// A live mobility metric the coaching layer can cue on.
enum MobilityCueMetric: Sendable {
    case returnToT
    case tControl
}

/// The bridge from detection to the coaching taxonomy: maps live metrics to the
/// `Concept` that teaches them, so every cue can link to a concept. Court mobility maps cleanly today; swing technique has no concepts in the
/// current (tactical) taxonomy, so swing cues intentionally carry no concept ID rather
/// than force-fitting one.
enum MetricConceptMap {
    /// "Recover Through the Middle" — movement / foundation.
    static let returnToT = "return-through-the-middle"
    /// "Own the T" — positioning / foundation.
    static let tControl = "control-the-t"

    static func conceptID(forMobilityMetric metric: MobilityCueMetric) -> String {
        switch metric {
        case .returnToT: return returnToT
        case .tControl: return tControl
        }
    }
}
