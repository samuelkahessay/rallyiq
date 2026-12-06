import Foundation
import Observation

/// One spoken coaching cue, tagged with the coaching concept it teaches when the metric
/// maps into the taxonomy (see `MetricConceptMap`).
struct CoachCue: Sendable, Equatable {
    var spokenText: String
    var focusArea: String?
    var conceptID: String?
    /// Whether the cue reinforces good form (true), corrects it (false), or is neutral (nil) —
    /// drives the overlay's green check vs corrective arrow. See `CoachingCueTone`.
    var isReinforcing: Bool? = nil
}

/// Seam over speech output so the director can be tested silently.
@MainActor
protocol CueSpeaking: AnyObject {
    var isSpeaking: Bool { get }
    func speak(_ text: String)
    func stop()
}

extension SpeechCueSpeaker: CueSpeaking {}

/// One coaching voice for every lens. Routes analyzer events through governed decisions
/// — quiet during rapid play, one cue at a time, never from untrusted numbers — then
/// generates coach language and speaks it.
///
/// Swing cues go through `CueGovernor` against the player's own metric baseline. Court
/// mobility cues fire only under a full-quality calibration lock, only when a completed
/// return-to-T is markedly slower than the player's own session median, and never more
/// than once per rate-limit window.
@MainActor
@Observable
final class CoachingDirector {
    private(set) var lastCue: CoachCue?

    /// The cue the glanceable overlay should show right now: `lastCue`, but only while it is still
    /// fresh (within `cueTTL`). A delivered correction must not pin on screen indefinitely across
    /// later swings or after the player leaves the frame (the latched "EXTEND" bug).
    var activeCue: CoachCue? {
        guard let lastCue, let lastCueAt, now().timeIntervalSince(lastCueAt) < cueTTL else { return nil }
        return lastCue
    }

    private let coach: any SwingCoaching
    private let speaker: any CueSpeaking
    private var governor: CueGovernor
    private var baseline = SwingMetricsBaseline()
    private var recentCues: [String] = []
    private var isGeneratingCue = false
    private let now: () -> Date
    /// How long a delivered cue stays on the glanceable overlay before it clears.
    private let cueTTL: TimeInterval
    private var lastCueAt: Date?

    // Court mobility cue state — per-player return-to-T history for the session.
    private var returnHistories: [CourtPlayerSlot: [TimeInterval]] = [:]
    private var seenReturnCounts: [CourtPlayerSlot: Int] = [:]
    private var lastMobilityCueAt: Date?
    private let mobilityCueMinimumInterval: TimeInterval
    private let mobilityMinimumSamples = 4
    private let mobilitySlowFactor = 1.5

    init(
        coach: any SwingCoaching = SwingCoachFactory.make(),
        speaker: any CueSpeaking = SpeechCueSpeaker(),
        governor: CueGovernor = CueGovernor(),
        mobilityCueMinimumInterval: TimeInterval = 20,
        cueTTL: TimeInterval = 5,
        now: @escaping () -> Date = Date.init
    ) {
        self.coach = coach
        self.speaker = speaker
        self.governor = governor
        self.mobilityCueMinimumInterval = mobilityCueMinimumInterval
        self.cueTTL = cueTTL
        self.now = now
    }

    func prewarm() async {
        await coach.prewarm()
    }

    func sessionSummary(for swings: [SwingEvent]) async -> String? {
        await coach.sessionSummary(for: swings)
    }

    func stopSpeaking() {
        speaker.stop()
    }

    /// Clears the on-screen cue immediately — used on stage exit so a correction never lingers into
    /// the summary screen or the next session.
    func clearActiveCue() {
        lastCue = nil
        lastCueAt = nil
    }

    // MARK: - Swing lens

    /// Decides whether a swing warrants a spoken cue, then generates and speaks it. The
    /// governor compares the swing against the player's running baseline and rate-limits,
    /// so the coach stays quiet during rapid drilling and speaks up on notable swings.
    /// Swing cues carry no concept ID — the current taxonomy is tactical, and an honest
    /// nil beats a force-fitted link.
    func handleSwing(
        _ record: SwingRecord,
        mount: CameraMountPitch,
        handedness: PlayerHandedness,
        swingCount: Int
    ) {
        let event = record.event
        // Clear a stale on-screen cue as new swings arrive, so a correction doesn't pin until the
        // next cue is delivered.
        if lastCue != nil, activeCue == nil { clearActiveCue() }
        let decision = governor.decision(
            for: event,
            baseline: baseline,
            now: event.contactTime,
            isSpeaking: speaker.isSpeaking,
            isGenerating: isGeneratingCue
        )
        baseline.add(event.metrics)

        guard case .requestCue(let deviations) = decision else { return }
        isGeneratingCue = true
        let context = SwingSessionContext(
            deviations: deviations,
            recentCues: recentCues,
            mount: mount,
            handedness: handedness,
            swingCount: swingCount
        )
        Task { [weak self] in
            guard let self else { return }
            if let result = await self.coach.cue(for: event, context: context) {
                self.deliver(CoachCue(
                    spokenText: result.spokenText,
                    focusArea: result.focusArea,
                    conceptID: nil,
                    isReinforcing: CoachingCueTone.isReinforcing(
                        focusArea: result.focusArea,
                        deviations: deviations
                    )
                ))
            }
            self.isGeneratingCue = false
        }
    }

    // MARK: - Court lens

    /// Evaluates fresh mobility totals for a coachable moment. Only a full-quality
    /// calibration may coach movement — degraded or absent homographies produce numbers
    /// too shaky to speak about.
    /// Returns the cue it delivered (so the engine can log it with video time), or nil.
    @discardableResult
    func handleMobility(_ mobility: CourtMobilitySnapshot, calibrationQuality: CalibrationQuality?) -> CoachCue? {
        guard calibrationQuality == .full else { return nil }
        for player in mobility.players {
            guard player.returnToTCount > seenReturnCounts[player.slot, default: 0],
                  let latest = player.latestReturnToTSeconds else { continue }
            seenReturnCounts[player.slot] = player.returnToTCount
            returnHistories[player.slot, default: []].append(latest)

            let history = returnHistories[player.slot, default: []]
            guard history.count >= mobilityMinimumSamples,
                  let median = Self.median(of: history),
                  latest >= mobilitySlowFactor * median,
                  canSpeakMobilityCue else { continue }

            lastMobilityCueAt = now()
            let cue = CoachCue(
                spokenText: "Recover to the T quicker after your shot.",
                focusArea: "movement",
                conceptID: MetricConceptMap.returnToT
            )
            deliver(cue)
            return cue // at most one mobility cue per snapshot
        }
        return nil
    }

    /// Session boundary: the court (or camera placement) may have changed, so per-player
    /// return baselines from the old session must not judge the new one.
    func resetMobilityBaseline() {
        returnHistories = [:]
        seenReturnCounts = [:]
    }

    // MARK: - Delivery

    private func deliver(_ cue: CoachCue) {
        speaker.speak(cue.spokenText)
        lastCue = cue
        lastCueAt = now()
        recentCues.append(cue.spokenText)
        if recentCues.count > 2 {
            recentCues.removeFirst(recentCues.count - 2)
        }
    }

    private var canSpeakMobilityCue: Bool {
        guard !speaker.isSpeaking, !isGeneratingCue else { return false }
        guard let last = lastMobilityCueAt else { return true }
        return now().timeIntervalSince(last) >= mobilityCueMinimumInterval
    }

    private static func median(of values: [TimeInterval]) -> TimeInterval? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[middle - 1] + sorted[middle]) / 2
        }
        return sorted[middle]
    }
}
