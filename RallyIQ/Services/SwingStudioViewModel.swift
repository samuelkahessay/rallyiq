import CoreGraphics
import Foundation
import Observation

/// Orchestrates a Swing Studio session around the shared `LiveVisionEngine`: owns the
/// setup → live → summary staging, persistence, and the coaching voice. The engine owns
/// capture, inference, and the live overlay state; this view model reads it.
@MainActor
@Observable
final class SwingStudioViewModel {
    enum Stage: Equatable {
        case setup
        case live
        case summary
    }

    private(set) var stage: Stage = .setup
    var handedness: PlayerHandedness = .right

    let engine: LiveVisionEngine
    let motionMonitor = MotionPitchMonitor()

    var camera: LiveCamera { engine.camera }

    // Live overlay + session state the view observes, read from the engine.
    var latestPose: PoseFrame? { engine.state.latestPose }
    var currentPhase: SwingPhase { engine.state.swingPhase }
    var wristTrail: [PlanarVector] { engine.state.wristTrail }
    var swings: [SwingRecord] { engine.state.swings }
    var bodyVisible: Bool { engine.state.health.poseVisible }

    private(set) var recordingURL: URL?
    private(set) var startedAt: Date?
    private(set) var finishedAt: Date?
    private(set) var summaryText: String?

    var lastCue: String? { engine.coaching.activeCue?.spokenText }
    /// The active cue's focus area (`prep`, `swing-path`, `contact`, `follow-through`, `footwork`,
    /// `movement`) — drives the glanceable overlay symbol. The full sentence stays in `lastCue`
    /// (spoken aloud); the overlay only needs the direction. Reads `activeCue`, not the raw last
    /// cue, so a stale correction clears from the HUD instead of pinning.
    var lastCueFocusArea: String? { engine.coaching.activeCue?.focusArea }
    /// Whether the active cue praises good form (true) vs corrects (false) — swaps the overlay's
    /// corrective arrow for a green check.
    var lastCueIsReinforcing: Bool? { engine.coaching.activeCue?.isReinforcing }

    let store: SwingStudioStore

    init(store: SwingStudioStore = SwingStudioStore()) {
        self.store = store
        self.engine = LiveVisionEngine(lens: .swing(handedness: .right))
        engine.swingMountProvider = { [motionMonitor] in motionMonitor.reading.mount }
    }

    var sourceSize: CGSize { camera.videoSize }
    var pitchReading: CameraPitchReading { motionMonitor.reading }

    var sessionDuration: TimeInterval? {
        guard let startedAt else { return nil }
        return (finishedAt ?? Date()).timeIntervalSince(startedAt)
    }

    /// True when the device is hot enough that sustained 60fps capture + inference should be
    /// eased off; surfaced to the live HUD so the player knows to shorten the session.
    var isThermallyStressed: Bool {
        engine.state.health.isThermallyStressed
    }

    // MARK: - Lifecycle

    func onAppear() async {
        motionMonitor.start()
        await engine.start()
        await engine.coaching.prewarm()
    }

    func onDisappear() {
        engine.shutdown()
        motionMonitor.stop()
        engine.coaching.stopSpeaking()
        engine.coaching.clearActiveCue()
    }

    // MARK: - Intents

    /// Toggles between the back and front cameras during setup, keeping the pitch monitor's
    /// facing in sync so the level chip reflects the active lens.
    func flipCamera() {
        guard stage == .setup else { return }
        camera.flipCamera()
        motionMonitor.cameraFacing = camera.facing
    }

    func startPractice() async {
        guard camera.canUseCamera, stage == .setup else { return }
        // Rebuild the analyzers so detection uses the handedness chosen during setup.
        await engine.updateLens(.swing(handedness: handedness))
        recordingURL = await engine.beginSession()
        startedAt = Date()
        finishedAt = nil
        stage = .live
    }

    func endPractice() async {
        guard stage == .live else { return }
        finishedAt = Date()
        recordingURL = await engine.endSession() ?? recordingURL
        engine.coaching.stopSpeaking()
        engine.coaching.clearActiveCue()
        stage = .summary
        summaryText = await engine.coaching.sessionSummary(for: swings.map(\.event))
    }

    /// Commits the finished session (video + per-swing records) to the library.
    @discardableResult
    func saveSession() -> SwingPracticeSession? {
        guard let recordingURL else { return nil }
        let session = SwingPracticeSession(
            durationSeconds: sessionDuration,
            videoRelativePath: "",
            swingsRelativePath: "",
            swingCount: swings.count,
            mountPitch: pitchReading.mount,
            handedness: handedness,
            summaryText: summaryText
        )
        let stored = store.saveSession(temporaryVideoURL: recordingURL, swings: swings, session: session)
        self.recordingURL = nil
        return stored
    }

    /// Discards the finished recording without saving.
    func discardSession() {
        if let recordingURL {
            try? FileManager.default.removeItem(at: recordingURL)
        }
        recordingURL = nil
    }

}
