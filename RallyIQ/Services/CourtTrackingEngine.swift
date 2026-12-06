import CoreGraphics
import Foundation

/// Owns the court-space player tracker behind an actor boundary. Callers run their own detector
/// and back-pressure (the pipeline's single-in-flight gates) and hand ready detections in — the
/// engine adds only the tracking state, the thermal cadence, and last-snapshot memoization.
actor CourtTrackingEngine {
    private var tracker = CourtPlayerTracker()
    private var mobility = CourtMobilityAccumulator()
    private var lastProcessedTime: TimeInterval?
    private var lastSnapshot: CourtTrackingSnapshot?

    /// Session-boundary reset: tracks AND accumulated mobility totals are gone.
    func reset() {
        resetTracks()
        mobility.reset()
    }

    /// Live per-player mobility accumulated over the session so far (distance, T-control share,
    /// return-to-T times). Survives brief calibration losses — only a session boundary clears it.
    func currentMobility() -> CourtMobilitySnapshot {
        mobility.snapshot
    }

    func process(
        detections: [CourtPlayerDetection],
        time: TimeInterval,
        calibration: CourtCalibrationFit?
    ) -> CourtTrackingSnapshot? {
        guard let calibration else {
            // Calibration dropped mid-session: the tracks are meaningless without a homography,
            // but the mobility totals accumulated so far are still the session's truth — keep them.
            resetTracks()
            return nil
        }
        guard shouldProcess(time: time) else {
            return lastSnapshot
        }
        lastProcessedTime = time
        let snapshot = tracker.update(
            detections: detections,
            time: time,
            homography: calibration.homography,
            calibrationQuality: calibration.quality
        )
        lastSnapshot = snapshot
        _ = mobility.update(with: snapshot)
        return snapshot
    }

    private func resetTracks() {
        tracker.reset()
        lastProcessedTime = nil
        lastSnapshot = nil
    }

    private func shouldProcess(time: TimeInterval) -> Bool {
        guard let lastProcessedTime else {
            return true
        }
        return time - lastProcessedTime >= minimumProcessInterval
    }

    private var minimumProcessInterval: TimeInterval {
        isThermallyStressed ? 0.3 : 0.18
    }

    private var isThermallyStressed: Bool {
        ThermalCadence.current.isStressed
    }
}
