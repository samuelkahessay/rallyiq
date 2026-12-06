import AVFoundation
import Foundation
import XCTest
@testable import RallyIQ

@MainActor
final class CoachingDirectorTests: XCTestCase {
    private func mobility(
        returnCount: Int,
        latestReturnSeconds: TimeInterval?
    ) -> CourtMobilitySnapshot {
        CourtMobilitySnapshot(players: [
            CourtPlayerMobility(
                slot: .player1,
                distanceM: 10,
                observedTimeSeconds: 60,
                tControlSeconds: 20,
                tControlShare: 0.33,
                latestReturnToTSeconds: latestReturnSeconds,
                averageReturnToTSeconds: latestReturnSeconds,
                returnToTCount: returnCount,
                validSampleCount: returnCount
            )
        ])
    }

    private func makeDirector(now: @escaping () -> Date = { Date(timeIntervalSinceReferenceDate: 0) })
        -> (CoachingDirector, SpySpeaker) {
        let speaker = SpySpeaker()
        let director = CoachingDirector(
            coach: SilentCoach(),
            speaker: speaker,
            now: now
        )
        return (director, speaker)
    }

    func testMobilityCueFiresOnSlowReturnAtFullQualityWithConceptLink() {
        let (director, speaker) = makeDirector()
        // Four normal returns build the session baseline; no cue yet.
        for count in 1...4 {
            director.handleMobility(mobility(returnCount: count, latestReturnSeconds: 2.0), calibrationQuality: .full)
        }
        XCTAssertTrue(speaker.spoken.isEmpty)
        // A return 2× the median is notably slow: one cue, concept-tagged.
        director.handleMobility(mobility(returnCount: 5, latestReturnSeconds: 4.0), calibrationQuality: .full)
        XCTAssertEqual(speaker.spoken.count, 1)
        XCTAssertEqual(director.lastCue?.conceptID, MetricConceptMap.returnToT)
    }

    func testMobilityCueSuppressedWhenCalibrationIsNotFull() {
        let (director, speaker) = makeDirector()
        for count in 1...4 {
            director.handleMobility(mobility(returnCount: count, latestReturnSeconds: 2.0), calibrationQuality: .degraded)
        }
        director.handleMobility(mobility(returnCount: 5, latestReturnSeconds: 6.0), calibrationQuality: .degraded)
        director.handleMobility(mobility(returnCount: 6, latestReturnSeconds: 6.0), calibrationQuality: nil)
        XCTAssertTrue(speaker.spoken.isEmpty)
        XCTAssertNil(director.lastCue)
    }

    func testMobilityCueRateLimited() {
        var currentTime = Date(timeIntervalSinceReferenceDate: 0)
        let (director, speaker) = makeDirector(now: { currentTime })
        for count in 1...4 {
            director.handleMobility(mobility(returnCount: count, latestReturnSeconds: 2.0), calibrationQuality: .full)
        }
        director.handleMobility(mobility(returnCount: 5, latestReturnSeconds: 4.0), calibrationQuality: .full)
        XCTAssertEqual(speaker.spoken.count, 1)
        // Another slow return right away stays quiet; after the window it may speak again.
        director.handleMobility(mobility(returnCount: 6, latestReturnSeconds: 4.5), calibrationQuality: .full)
        XCTAssertEqual(speaker.spoken.count, 1)
        currentTime = currentTime.addingTimeInterval(30)
        director.handleMobility(mobility(returnCount: 7, latestReturnSeconds: 4.5), calibrationQuality: .full)
        XCTAssertEqual(speaker.spoken.count, 2)
    }

    func testResetMobilityBaselineForgetsHistory() {
        let (director, speaker) = makeDirector()
        for count in 1...4 {
            director.handleMobility(mobility(returnCount: count, latestReturnSeconds: 2.0), calibrationQuality: .full)
        }
        director.resetMobilityBaseline()
        // Post-reset the count restarts and history is gone: no cue without a new baseline.
        director.handleMobility(mobility(returnCount: 1, latestReturnSeconds: 6.0), calibrationQuality: .full)
        XCTAssertTrue(speaker.spoken.isEmpty)
    }

    func testHandleMobilityReturnsDeliveredCueAndNilOtherwise() {
        let (director, _) = makeDirector()
        // Not full quality → nil.
        XCTAssertNil(director.handleMobility(mobility(returnCount: 1, latestReturnSeconds: 2.0), calibrationQuality: .degraded))
        // Building the baseline delivers nothing → nil.
        for count in 1...4 {
            XCTAssertNil(director.handleMobility(mobility(returnCount: count, latestReturnSeconds: 2.0), calibrationQuality: .full))
        }
        // A notably slow return fires → returns the delivered cue (same as lastCue).
        let cue = director.handleMobility(mobility(returnCount: 5, latestReturnSeconds: 4.0), calibrationQuality: .full)
        XCTAssertEqual(cue?.conceptID, MetricConceptMap.returnToT)
        XCTAssertEqual(cue, director.lastCue)
    }

    // A delivered cue drives a glanceable HUD symbol; it must expire so it doesn't pin on
    // screen across later swings / after the player leaves the frame (the latched "EXTEND" bug).
    func testActiveCueExpiresAfterItsTTLSoItDoesNotPinOnScreen() {
        var clock = Date(timeIntervalSinceReferenceDate: 0)
        let (director, _) = makeDirector(now: { clock })
        for count in 1...4 {
            director.handleMobility(mobility(returnCount: count, latestReturnSeconds: 2.0), calibrationQuality: .full)
        }
        director.handleMobility(mobility(returnCount: 5, latestReturnSeconds: 4.0), calibrationQuality: .full)
        XCTAssertNotNil(director.activeCue, "a freshly delivered cue should be active")
        clock = clock.addingTimeInterval(6)
        XCTAssertNil(director.activeCue, "a stale cue must clear, not pin on screen forever")
    }
}

@MainActor
private final class SpySpeaker: CueSpeaking {
    private(set) var spoken: [String] = []
    var isSpeaking: Bool { false }
    func speak(_ text: String) { spoken.append(text) }
    func stop() {}
}

private struct SilentCoach: SwingCoaching {
    func prewarm() async {}
    func cue(for swing: SwingEvent, context: SwingSessionContext) async -> CoachingCueResult? { nil }
    func sessionSummary(for swings: [SwingEvent]) async -> String? { nil }
}

/// The policy deciding whether coaching resumes after an audio interruption (call/Siri).
/// The AVAudioSession wiring is device-only, but the decision is pure and unit-tested here.
final class SpeechCueSpeakerPolicyTests: XCTestCase {
    func testInterruptionBeganAlwaysPauses() {
        XCTAssertEqual(SpeechCueSpeaker.interruptionResponse(type: .began, shouldResume: false), .pause)
        XCTAssertEqual(SpeechCueSpeaker.interruptionResponse(type: .began, shouldResume: true), .pause)
    }

    func testInterruptionEndedResumesOnlyWhenSystemSaysShouldResume() {
        // The bug: coaching went permanently silent after an interruption. .ended + shouldResume must resume.
        XCTAssertEqual(SpeechCueSpeaker.interruptionResponse(type: .ended, shouldResume: true), .resume)
        XCTAssertEqual(SpeechCueSpeaker.interruptionResponse(type: .ended, shouldResume: false), .stayIdle)
    }
}
