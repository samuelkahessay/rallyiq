import XCTest
@testable import RallyIQ

final class TemplateSwingCoachTests: XCTestCase {
    private let coach = TemplateSwingCoach()

    func testDeviationDrivesAFocusedCue() async {
        let context = SwingSessionContext(
            deviations: [MetricDeviation(key: .prepEarliness, zScore: -2.1)],
            recentCues: [],
            mount: .level,
            handedness: .right,
            swingCount: 6
        )
        let cue = await coach.cue(for: event(), context: context)
        XCTAssertEqual(cue?.focusArea, "prep")
        XCTAssertEqual(cue?.spokenText, "Get your racquet up earlier.")
    }

    func testImprovingDeviationGivesPositiveReinforcement() async {
        let context = SwingSessionContext(
            deviations: [MetricDeviation(key: .peakWristSpeed, zScore: 2.4)],
            recentCues: [],
            mount: .level,
            handedness: .right,
            swingCount: 8
        )
        let cue = await coach.cue(for: event(), context: context)
        XCTAssertEqual(cue?.focusArea, "contact")
        XCTAssertEqual(cue?.spokenText, "Good racquet head speed.")
    }

    func testNoDeviationFallsBackToGenericCue() async {
        let context = SwingSessionContext(
            deviations: [],
            recentCues: [],
            mount: .level,
            handedness: .right,
            swingCount: 0
        )
        let cue = await coach.cue(for: event(), context: context)
        XCTAssertNotNil(cue)
        XCTAssertFalse(cue!.spokenText.isEmpty)
    }

    func testSessionSummaryMentionsSwingCount() async {
        let summary = await coach.sessionSummary(for: [event(), event()])
        XCTAssertNotNil(summary)
        XCTAssertTrue(summary!.contains("2 swings"))
    }

    private func event() -> SwingEvent {
        let metrics = SwingMetrics(
            prepHeight: 0.5, prepEarliness: 0.4, elbowPrepAngle: 120, wristCockAngle: 60,
            shoulderRotationProxy: 30, swingPlaneFlatness: 0.05, pathSmoothness: 0.8,
            followThroughExtension: 1.2, lungeDepth: 0.2,
            contactPoint: ContactPointEstimate(lateralOffset: 0.3, height: -0.1), peakWristSpeed: 6
        )
        return SwingEvent(index: 0, phaseTimes: [.contact: 1.0], timeRange: 0...2,
                          shotType: .forehand, metrics: metrics)
    }
}
