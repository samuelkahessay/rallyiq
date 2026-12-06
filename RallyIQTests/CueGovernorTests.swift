import XCTest
@testable import RallyIQ

final class CueGovernorTests: XCTestCase {
    private func metrics(prepEarliness: Double = 0.4, peakWristSpeed: Double = 6.0) -> SwingMetrics {
        SwingMetrics(
            prepHeight: 0.5,
            prepEarliness: prepEarliness,
            elbowPrepAngle: 120,
            wristCockAngle: 60,
            shoulderRotationProxy: 30,
            swingPlaneFlatness: 0.05,
            pathSmoothness: 0.8,
            followThroughExtension: 1.2,
            lungeDepth: 0.2,
            contactPoint: ContactPointEstimate(lateralOffset: 0.3, height: -0.1),
            peakWristSpeed: peakWristSpeed
        )
    }

    private func event(index: Int, metrics: SwingMetrics) -> SwingEvent {
        SwingEvent(
            index: index,
            phaseTimes: [.contact: 1.0],
            timeRange: 0...2,
            shotType: .forehand,
            metrics: metrics
        )
    }

    func testFirstSwingAlwaysRequestsCue() {
        var governor = CueGovernor()
        let decision = governor.decision(
            for: event(index: 0, metrics: metrics()),
            baseline: SwingMetricsBaseline(),
            now: 0,
            isSpeaking: false,
            isGenerating: false
        )
        guard case .requestCue = decision else { return XCTFail("expected a cue on the first swing") }
    }

    func testSpeakingOrGeneratingSuppressesCue() {
        var governor = CueGovernor()
        XCTAssertEqual(
            governor.decision(for: event(index: 0, metrics: metrics()), baseline: SwingMetricsBaseline(),
                              now: 0, isSpeaking: true, isGenerating: false),
            .skip
        )
        XCTAssertEqual(
            governor.decision(for: event(index: 0, metrics: metrics()), baseline: SwingMetricsBaseline(),
                              now: 0, isSpeaking: false, isGenerating: true),
            .skip
        )
    }

    func testCuesAreRateLimitedWithinTheMinimumInterval() {
        var governor = CueGovernor(minimumInterval: 12, cadence: 5)
        let baseline = SwingMetricsBaseline()
        _ = governor.decision(for: event(index: 0, metrics: metrics()), baseline: baseline,
                              now: 0, isSpeaking: false, isGenerating: false)
        let soon = governor.decision(for: event(index: 1, metrics: metrics()), baseline: baseline,
                                     now: 5, isSpeaking: false, isGenerating: false)
        XCTAssertEqual(soon, .skip)
    }

    func testCadenceTriggersCueAfterInterval() {
        var governor = CueGovernor(minimumInterval: 12, cadence: 5)
        var baseline = SwingMetricsBaseline()
        for _ in 0..<5 { baseline.add(metrics()) } // stable baseline, no deviations
        _ = governor.decision(for: event(index: 0, metrics: metrics()), baseline: baseline,
                              now: 0, isSpeaking: false, isGenerating: false)
        let decision = governor.decision(for: event(index: 5, metrics: metrics()), baseline: baseline,
                                         now: 20, isSpeaking: false, isGenerating: false)
        guard case .requestCue(let deviations) = decision else {
            return XCTFail("expected a cadence cue")
        }
        XCTAssertTrue(deviations.isEmpty)
    }

    func testMetricDeviationTriggersPrioritizedCue() {
        var governor = CueGovernor(minimumInterval: 12, cadence: 50)
        var baseline = SwingMetricsBaseline()
        // Build a baseline with some spread in prep earliness.
        for value in [0.40, 0.42, 0.38, 0.41, 0.39] {
            baseline.add(metrics(prepEarliness: value))
        }
        _ = governor.decision(for: event(index: 0, metrics: metrics()), baseline: baseline,
                              now: 0, isSpeaking: false, isGenerating: false)

        // A swing with very late prep should deviate strongly from the baseline.
        let lateMetrics = metrics(prepEarliness: 0.05)
        let decision = governor.decision(for: event(index: 2, metrics: lateMetrics), baseline: baseline,
                                         now: 20, isSpeaking: false, isGenerating: false)
        guard case .requestCue(let deviations) = decision else {
            return XCTFail("expected a deviation cue")
        }
        XCTAssertEqual(deviations.first?.key, .prepEarliness)
    }

    func testNonNotableSwingIsSkippedBetweenCadenceHits() {
        var governor = CueGovernor(minimumInterval: 12, cadence: 5)
        var baseline = SwingMetricsBaseline()
        for _ in 0..<5 { baseline.add(metrics()) }
        _ = governor.decision(for: event(index: 0, metrics: metrics()), baseline: baseline,
                              now: 0, isSpeaking: false, isGenerating: false)
        let decision = governor.decision(for: event(index: 3, metrics: metrics()), baseline: baseline,
                                         now: 20, isSpeaking: false, isGenerating: false)
        XCTAssertEqual(decision, .skip)
    }
}
