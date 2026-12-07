import Foundation

/// Which bundled Core ML models can actually be LOADED — surfaced so the UI never implies
/// analysis a missing (or present-but-unloadable) model can't deliver. Probing actual
/// loadability, not mere file presence, means a corrupt/incompatible model degrades honestly
/// to manual instead of silently failing while the HUD claims the model is available.
struct ModelAvailability: Sendable, Equatable {
    var courtKeypoints: Bool

    static func probe(bundle: Bundle = .main) -> ModelAvailability {
        ModelAvailability(
            courtKeypoints: VisionCourtKeypointDetector.loadValidatedModel(
                named: VisionCourtKeypointDetector.bundledModelName,
                bundle: bundle
            ) != nil
        )
    }
}

/// Calibration trust, as far as the live overlay is concerned. `.none` covers every state
/// without a drawable fit (idle, warming up, fallback-to-manual).
enum CalibrationHealth: Sendable, Equatable {
    case none
    case locked(CalibrationQuality)
    case rechecking(CalibrationQuality)
}

/// Cross-lens engine health — the honesty panel. Everything the HUD needs to say "this is
/// how much you can trust what you're seeing" comes from here, the same source that gates
/// the analytics.
struct LiveVisionHealth {
    var camera: CameraStatus = .idle
    /// Swing lens: a body pose with visible shoulders + hips is currently tracked.
    var poseVisible = false
    var calibration: CalibrationHealth = .none
    /// Court lens: at least one tracked player is coasting on a stale position.
    var trackingCoasting = false
    var modelsAvailable = ModelAvailability(courtKeypoints: false)
    var isThermallyStressed: Bool { ThermalCadence.current.isStressed }
}

/// The single observable truth the overlays and HUD render from — one struct for both
/// lenses, populated by whichever analyzers the active lens runs.
struct LiveVisionState {
    // Swing lens
    var latestPose: PoseFrame?
    var swingPhase: SwingPhase = .idle
    var wristTrail: [PlanarVector] = []
    var swings: [SwingRecord] = []

    // Court lens
    var courtFit: CourtCalibrationFit?
    var courtFitIsRechecking = false
    var courtDebugLine = ""
    var playerObservations: [CourtPlayerDetection] = []
    /// Recording-relative time of the frame `playerObservations` came from, in milliseconds.
    /// Lets capture stamp the calibration frame when auto-seeding player start positions.
    var playerObservationTimeMs: Int = 0
    var tracking: CourtTrackingSnapshot?
    var mobility: CourtMobilitySnapshot?
    /// A finished (or aborted-but-written) court recording awaiting use/retake.
    var finishedRecordingURL: URL?
    /// Human-readable reason the last recording failed to finalize, if it did.
    var lastRecordingError: String?

    // Both lenses
    var health = LiveVisionHealth()
}
