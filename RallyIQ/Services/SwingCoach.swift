import FoundationModels
import Foundation

/// A short coaching cue produced for one swing, plus the area it focuses on.
struct CoachingCueResult: Sendable, Equatable {
    var spokenText: String
    var focusArea: String
}

/// Context handed to the coach for one swing: which metrics deviated, the last couple of
/// spoken cues (to avoid repetition), and the mount/handedness for phrasing.
struct SwingSessionContext: Sendable {
    var deviations: [MetricDeviation]
    var recentCues: [String]
    var mount: CameraMountPitch
    var handedness: PlayerHandedness
    var swingCount: Int
}

/// Seam over coaching so the on-device LLM and the deterministic template share one shape,
/// and the view model never cares which is active.
protocol SwingCoaching: Sendable {
    func prewarm() async
    func cue(for swing: SwingEvent, context: SwingSessionContext) async -> CoachingCueResult?
    func sessionSummary(for swings: [SwingEvent]) async -> String?
}

extension SwingCoaching {
    func prewarm() async {}
}

/// Picks the on-device Foundation Models coach when Apple Intelligence is available, and the
/// deterministic template coach otherwise.
enum SwingCoachFactory {
    static func make() -> any SwingCoaching {
        if case .available = SystemLanguageModel.default.availability {
            return FoundationModelsSwingCoach()
        }
        return TemplateSwingCoach()
    }
}

// MARK: - Foundation Models coach

/// Guided-generation output: the model must return one short imperative cue and a focus tag.
@Generable
struct CoachingCue {
    @Guide(description: "One imperative spoken squash coaching cue, at most 12 words")
    var spokenText: String

    @Guide(.anyOf(["prep", "swing-path", "contact", "follow-through", "footwork"]))
    var focusArea: String
}

/// Turns swing metrics into a spoken cue using Apple's on-device ~3B language model. Runs
/// fully offline on the Neural Engine. Falls back to the template coach on timeout or error
/// so a slow generation never blocks the next swing.
actor FoundationModelsSwingCoach: SwingCoaching {
    private let session: LanguageModelSession
    private let fallback = TemplateSwingCoach()

    init() {
        session = LanguageModelSession(instructions: Self.instructions)
    }

    private static let instructions = """
    You are a concise squash coach giving live feedback after each practice swing. \
    Reply with a single imperative cue of at most 12 words focused on one thing to fix or \
    reinforce. Be specific and encouraging. Never use more than one sentence.
    """

    func prewarm() async {
        session.prewarm()
    }

    func cue(for swing: SwingEvent, context: SwingSessionContext) async -> CoachingCueResult? {
        let prompt = Self.prompt(for: swing, context: context)
        do {
            return try await withCoachTimeout(seconds: 4) { try await self.generate(prompt: prompt) }
        } catch {
            return await fallback.cue(for: swing, context: context)
        }
    }

    func sessionSummary(for swings: [SwingEvent]) async -> String? {
        guard !swings.isEmpty else { return nil }
        let prompt = Self.summaryPrompt(for: swings)
        do {
            return try await withCoachTimeout(seconds: 6) {
                try await self.session.respond(to: prompt).content
            }
        } catch {
            return await fallback.sessionSummary(for: swings)
        }
    }

    private func generate(prompt: String) async throws -> CoachingCueResult {
        let response = try await session.respond(
            to: prompt,
            generating: CoachingCue.self,
            options: GenerationOptions(temperature: 0.6, maximumResponseTokens: 60)
        )
        return CoachingCueResult(spokenText: response.content.spokenText, focusArea: response.content.focusArea)
    }

    private static func prompt(for swing: SwingEvent, context: SwingSessionContext) -> String {
        let m = swing.metrics
        var lines = [
            "Shot: \(swing.shotType.rawValue), \(context.handedness.rawValue)-handed.",
            "Prep height: \(round2(m.prepHeight)) torso units. Prep earliness: \(round2(m.prepEarliness))s.",
            "Elbow angle: \(Int(m.elbowPrepAngle))°. Path smoothness: \(round2(m.pathSmoothness)).",
            "Follow-through: \(round2(m.followThroughExtension)). Peak racquet speed: \(round2(m.peakWristSpeed))."
        ]
        if !context.deviations.isEmpty {
            let worst = context.deviations.map { "\($0.key.rawValue) (z=\(round2($0.zScore)))" }.joined(separator: ", ")
            lines.append("Notable vs this player's baseline: \(worst).")
        }
        if !context.recentCues.isEmpty {
            lines.append("Avoid repeating: \(context.recentCues.joined(separator: " / ")).")
        }
        lines.append("Give one cue.")
        return lines.joined(separator: "\n")
    }

    private static func summaryPrompt(for swings: [SwingEvent]) -> String {
        let count = swings.count
        let avgEarliness = swings.map(\.metrics.prepEarliness).reduce(0, +) / Double(count)
        let avgSpeed = swings.map(\.metrics.peakWristSpeed).reduce(0, +) / Double(count)
        return """
        Summarize this squash solo practice in 2 short encouraging sentences with one focus \
        for next time. Swings: \(count). Average prep earliness: \(round2(avgEarliness))s. \
        Average peak racquet speed: \(round2(avgSpeed)).
        """
    }
}

// MARK: - Template coach

/// Deterministic fallback coach used when Apple Intelligence is unavailable and in tests.
/// Picks a cue from the swing's largest baseline deviation, or rotates generic cues early on.
struct TemplateSwingCoach: SwingCoaching {
    func cue(for swing: SwingEvent, context: SwingSessionContext) async -> CoachingCueResult? {
        if let worst = context.deviations.max(by: { abs($0.zScore) < abs($1.zScore) }) {
            let phrase = Self.phrase(for: worst.key, improving: worst.zScore >= 0)
            return CoachingCueResult(spokenText: phrase, focusArea: worst.key.focusArea)
        }
        let generic = Self.genericCues[context.swingCount % Self.genericCues.count]
        return CoachingCueResult(spokenText: generic, focusArea: "footwork")
    }

    func sessionSummary(for swings: [SwingEvent]) async -> String? {
        guard !swings.isEmpty else { return nil }
        let count = swings.count
        let avgEarliness = swings.map(\.metrics.prepEarliness).reduce(0, +) / Double(count)
        let avgSpeed = swings.map(\.metrics.peakWristSpeed).reduce(0, +) / Double(count)
        let forehands = swings.filter { $0.shotType == .forehand }.count
        return "You analyzed \(count) swings (\(forehands) forehand). "
            + "Average prep earliness \(round2(avgEarliness))s, peak racquet speed \(round2(avgSpeed)). "
            + "Next time, focus on getting the racquet up early and finishing through the ball."
    }

    private static func phrase(for key: SwingMetricsBaseline.MetricKey, improving: Bool) -> String {
        switch key {
        case .prepEarliness:
            return improving ? "Great early preparation — keep it up." : "Get your racquet up earlier."
        case .prepHeight:
            return improving ? "Nice high racquet prep." : "Lift your racquet higher before the swing."
        case .elbowPrepAngle:
            return improving ? "Good elbow shape on the backswing." : "Open your elbow on the backswing."
        case .pathSmoothness:
            return improving ? "Smooth swing path — well done." : "Swing through smoothly, don't rush it."
        case .followThroughExtension:
            return improving ? "Strong full follow-through." : "Follow through fully to your target."
        case .peakWristSpeed:
            return improving ? "Good racquet head speed." : "Accelerate through the contact point."
        }
    }

    private static let genericCues = [
        "Keep your eye on the ball through contact.",
        "Stay light on your feet and ready.",
        "Turn your shoulders into the shot.",
        "Lunge into the ball and recover to the T."
    ]
}

// MARK: - Helpers

private struct CoachTimeoutError: Error {}

private func withCoachTimeout<T: Sendable>(
    seconds: Double,
    operation: @escaping @Sendable () async throws -> T
) async throws -> T {
    try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            try await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
            throw CoachTimeoutError()
        }
        guard let result = try await group.next() else { throw CoachTimeoutError() }
        group.cancelAll()
        return result
    }
}

private func round2(_ value: Double) -> Double {
    (value * 100).rounded() / 100
}
