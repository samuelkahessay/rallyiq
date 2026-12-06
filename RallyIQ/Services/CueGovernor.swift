import Foundation

/// A metric that deviated notably from the player's session baseline, used to focus a
/// spoken coaching cue.
struct MetricDeviation: Sendable, Equatable {
    var key: SwingMetricsBaseline.MetricKey
    var zScore: Double
}

/// Resolves whether a cue reinforces good form or corrects it, from the deviation that drives its
/// focus area. The swing metrics are monotonic (more is better), so a positive z-score means the
/// player is above baseline in the good direction — praise, not a correction.
enum CoachingCueTone {
    /// `true` = reinforce (doing well), `false` = correct, `nil` = neutral/generic (no matching
    /// deviation, e.g. the first-swing or cadence cue).
    static func isReinforcing(focusArea: String, deviations: [MetricDeviation]) -> Bool? {
        // Deviations arrive sorted by |z| desc, so the first match is the strongest signal driving
        // this focus area. Positive z = above baseline in the good direction = praise.
        guard let match = deviations.first(where: { $0.key.focusArea == focusArea }) else { return nil }
        return match.zScore >= 0
    }
}

enum CueDecision: Sendable, Equatable {
    case skip
    case requestCue(deviations: [MetricDeviation])
}

/// Pure policy that decides whether a given swing should trigger a spoken cue. Keeps the
/// coach from talking over rapid drill swings and prioritizes swings that deviate from the
/// player's own baseline. Time is injected so the policy is deterministic in tests.
struct CueGovernor: Sendable {
    var minimumInterval: TimeInterval
    var cadence: Int
    var deviationThreshold: Double

    private var lastCueTime: TimeInterval?

    init(minimumInterval: TimeInterval = 12, cadence: Int = 5, deviationThreshold: Double = 1.0) {
        self.minimumInterval = minimumInterval
        self.cadence = cadence
        self.deviationThreshold = deviationThreshold
    }

    mutating func decision(
        for swing: SwingEvent,
        baseline: SwingMetricsBaseline,
        now: TimeInterval,
        isSpeaking: Bool,
        isGenerating: Bool
    ) -> CueDecision {
        // Never queue a second cue while one is being spoken or generated.
        guard !isSpeaking, !isGenerating else { return .skip }

        // The first swing always gets a cue to confirm the player they're being coached.
        if swing.index == 0 {
            lastCueTime = now
            return .requestCue(deviations: [])
        }

        if let last = lastCueTime, now - last < minimumInterval {
            return .skip
        }

        let deviations = significantDeviations(for: swing.metrics, baseline: baseline)
        if !deviations.isEmpty {
            lastCueTime = now
            return .requestCue(deviations: deviations)
        }

        if cadence > 0, swing.index % cadence == 0 {
            lastCueTime = now
            return .requestCue(deviations: [])
        }

        return .skip
    }

    mutating func reset() { lastCueTime = nil }

    private func significantDeviations(
        for metrics: SwingMetrics,
        baseline: SwingMetricsBaseline
    ) -> [MetricDeviation] {
        SwingMetricsBaseline.MetricKey.allCases
            .compactMap { key -> MetricDeviation? in
                guard let z = baseline.zScore(key, in: metrics), abs(z) >= deviationThreshold else { return nil }
                return MetricDeviation(key: key, zScore: z)
            }
            .sorted { abs($0.zScore) > abs($1.zScore) }
    }
}
