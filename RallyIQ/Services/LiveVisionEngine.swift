import CoreGraphics
import CoreVideo
import Foundation
import Observation

/// The one live engine: owns the camera, the frame fan-out, and the per-lens analyzers,
/// and publishes a single `LiveVisionState` the overlays and HUD render from. "Just my
/// swing" and "full court movement" are two lenses on this same engine — adding a lens
/// means adding analyzers and overlay layers, not capture or distribution code.
@MainActor
@Observable
final class LiveVisionEngine {
    enum Lens: Equatable, Sendable {
        case swing(handedness: PlayerHandedness)
        case court
    }

    private(set) var lens: Lens
    let camera: LiveCamera
    private(set) var state = LiveVisionState()
    /// True between `beginSession()` and `endSession()` — swing records and session-scoped
    /// coaching only accumulate while active.
    private(set) var isSessionActive = false

    /// The one coaching voice: governed cues for both lenses, concept-tagged where the
    /// taxonomy covers the metric.
    let coaching = CoachingDirector()

    /// Mobility cues delivered during the current recording, each stamped with record-relative
    /// video time; assembled into the CourtReviewReport at save. Reset on each session boundary.
    private(set) var courtReviewCues: [CourtReviewCue] = []
    private var recordStartFrameTime: TimeInterval?

    /// Supplies the camera-mount pitch for swing cue phrasing (owned by the view model's
    /// motion monitor). Swing coaching is skipped while nil.
    var swingMountProvider: (() -> CameraMountPitch)?

    /// Bumped on lens changes and session-boundary resets so analyzer results still in
    /// flight on their taps can't write into freshly cleared state. Consumers read the
    /// current value at frame start and re-check it when publishing after actor hops.
    private var generation = 0

    // Swing lens analyzers.
    private var swingEngine: SwingAnalysisEngine?
    private var swingEventTask: Task<Void, Never>?
    private var swingTap: FrameTap?
    private let wristTrailLength = 28

    // Court lens analyzers.
    private var courtFeed: CourtAutoCalibrationFeed?
    private var courtPlayerDetector: (any CourtPlayerDetecting)?
    private var courtTracking: CourtTrackingEngine?
    private var calibrationTap: FrameTap?
    private var trackingTap: FrameTap?
    /// Minimum interval between frames each court Neural-Engine consumer (calibration and
    /// player detection) processes. Both taps share one interval so they widen together under
    /// thermal pressure rather than each independently loading the NE at the base rate; the
    /// `.fair` mid-tier steps the cadence up before the device is fully throttled. Evaluated
    /// when the taps are (re)built, so a lens change picks up the current thermal tier.
    private var courtDetectionInterval: TimeInterval {
        Self.courtDetectionInterval(for: .current)
    }

    nonisolated static func courtDetectionInterval(for cadence: ThermalCadence) -> TimeInterval {
        cadence.interval(base: 0.18, fair: 0.24, stressed: 0.3)
    }

    init(lens: Lens) {
        self.lens = lens
        switch lens {
        case .swing: self.camera = LiveCamera(profile: .swing)
        case .court: self.camera = LiveCamera(profile: .court)
        }
        state.health.modelsAvailable = .probe()
    }

    /// Requests camera (and, per profile, microphone) access, configures capture, and
    /// starts the lens's analyzers when the camera is usable.
    func start() async {
        await camera.requestAccessAndConfigure()
        state.health.camera = camera.status
        if camera.canUseCamera, !isRunning {
            startAnalyzers()
        }
    }

    /// Rebuilds the analyzers for a (possibly reconfigured) lens — e.g. the handedness
    /// chosen during setup — while the camera and preview stay up. Always rebuilds, so a
    /// session starts from analyzer state that matches the lens exactly.
    func updateLens(_ newLens: Lens) async {
        lens = newLens
        await teardownAnalyzers()
        if camera.canUseCamera {
            startAnalyzers()
        }
    }

    /// Starts a session and begins recording. The swing lens resets its analyzers to a
    /// fresh time base; the court lens records the scene as-is (an existing calibration
    /// lock is exactly what the recording should capture). Returns the URL the finished
    /// recording will land at.
    func beginSession() async -> URL? {
        switch lens {
        case .swing:
            await swingEngine?.reset()
            state.swings = []
            state.wristTrail = []
        case .court:
            state.finishedRecordingURL = nil
            state.lastRecordingError = nil
            camera.resumePreview()
        }
        isSessionActive = true
        return camera.beginRecording()
    }

    /// Ends the session and finalizes the recording. The swing lens tears down analysis
    /// and stops the camera (its summary screen has no preview); the court lens keeps the
    /// preview and analyzers live for the review/retake flow.
    @discardableResult
    func endSession() async -> URL? {
        isSessionActive = false
        switch lens {
        case .swing:
            swingTap?.invalidate()
            let url = try? await camera.finishRecording()
            await swingEngine?.finish()
            swingEventTask?.cancel()
            camera.stopSession()
            return url
        case .court:
            do {
                let url = try await camera.finishRecording()
                state.finishedRecordingURL = url
                return url
            } catch {
                state.lastRecordingError = error.localizedDescription
                return nil
            }
        }
    }

    /// Court flow: discard a finished recording and its file.
    func discardFinishedRecording() {
        if let url = state.finishedRecordingURL {
            try? FileManager.default.removeItem(at: url)
        }
        state.finishedRecordingURL = nil
    }

    /// Full teardown for view disappearance.
    func shutdown() {
        isSessionActive = false
        switch lens {
        case .swing:
            let engine = swingEngine
            Task { await engine?.finish() }
            swingTap?.invalidate()
            swingEventTask?.cancel()
            camera.stopSession()
        case .court:
            camera.stopSession()
            resetCourtSessionBoundary()
        }
    }

    // MARK: - Analyzer wiring

    private var isRunning: Bool {
        swingEngine != nil || courtFeed != nil
    }

    private func startAnalyzers() {
        switch lens {
        case .swing(let handedness):
            startSwingAnalyzers(handedness: handedness)
        case .court:
            startCourtAnalyzers()
        }
    }

    private func teardownAnalyzers() async {
        generation += 1
        swingTap?.invalidate()
        swingTap = nil
        swingEventTask?.cancel()
        swingEventTask = nil
        if let swingEngine {
            await swingEngine.finish()
        }
        swingEngine = nil
        calibrationTap?.invalidate()
        calibrationTap = nil
        trackingTap?.invalidate()
        trackingTap = nil
        courtFeed = nil
        courtPlayerDetector = nil
        courtTracking = nil
    }

    private func currentGeneration() -> Int {
        generation
    }

    // MARK: - Swing lens

    private func startSwingAnalyzers(handedness: PlayerHandedness) {
        let engine = SwingAnalysisEngine(
            estimator: VisionPoseEstimator(),
            classifier: HeuristicSwingClassifier(handedness: handedness),
            handedness: handedness
        )
        swingEngine = engine

        swingTap = camera.distributor.makeTap(label: "swing-analysis", minimumInterval: 0) { frame in
            await engine.process(frame)
        }

        let generation = self.generation
        swingEventTask = Task { [weak self] in
            for await event in engine.events {
                guard let self, self.generation == generation else { break }
                self.handle(event, handedness: handedness)
            }
        }
    }

    private func handle(_ event: SwingStudioEngineEvent, handedness: PlayerHandedness) {
        switch event {
        case .poseFrame(let pose):
            let update = Self.poseOverlayUpdate(for: pose, handedness: handedness)
            state.latestPose = update.pose
            state.health.poseVisible = update.bodyVisible
            if let wrist = update.appendWrist {
                state.wristTrail.append(wrist)
                if state.wristTrail.count > wristTrailLength {
                    state.wristTrail.removeFirst(state.wristTrail.count - wristTrailLength)
                }
            } else if update.pose == nil {
                // No trustworthy body this frame — drop the trail so a later valid pose doesn't
                // draw a bridge line across the gap.
                state.wristTrail.removeAll()
            }
        case .phaseChanged(let phase):
            state.swingPhase = phase
        case .swingDetected(let record):
            guard isSessionActive else { return }
            state.swings.append(record)
            if let mount = swingMountProvider?() {
                coaching.handleSwing(
                    record,
                    mount: mount,
                    handedness: handedness,
                    swingCount: state.swings.count
                )
            }
        case .trackingLost:
            state.health.poseVisible = false
            state.latestPose = nil
            state.wristTrail.removeAll()
        }
    }

    // MARK: - Court lens

    private func startCourtAnalyzers() {
        let feed = CourtAutoCalibrationFeed()
        let detector = VisionCourtPlayerDetector()
        let tracking = CourtTrackingEngine()
        courtFeed = feed
        courtPlayerDetector = detector
        courtTracking = tracking

        // Auto court calibration. Graceful-nil: with no bundled model this never
        // locks, and the overlay falls back to the manual tap fit. The tap gives
        // single-in-flight + latest-frame semantics, so throttled devices skip frames
        // instead of queueing pixel buffers from AVCapture's small fixed pool.
        calibrationTap = camera.distributor.makeTap(
            label: "court-calibration",
            minimumInterval: courtDetectionInterval
        ) { [weak self] frame in
            guard let self else { return }
            let generation = await self.currentGeneration()
            let sourceSize = CGSize(
                width: CVPixelBufferGetWidth(frame.pixelBuffer),
                height: CVPixelBufferGetHeight(frame.pixelBuffer)
            )
            let output = await feed.process(frame, sourceSize: sourceSize)
            await self.applyCourtCalibration(output, tracking: tracking, generation: generation)
        }

        // Player detection → court-space tracking → mobility, gated on a trusted fit.
        trackingTap = camera.distributor.makeTap(
            label: "court-tracking",
            minimumInterval: courtDetectionInterval
        ) { [weak self] frame in
            guard let self else { return }
            let generation = await self.currentGeneration()
            let sourceSize = CGSize(
                width: CVPixelBufferGetWidth(frame.pixelBuffer),
                height: CVPixelBufferGetHeight(frame.pixelBuffer)
            )
            let detections = await detector.detect(in: frame, sourceSize: sourceSize)
            // While the calibrator re-verifies a held lock the homography may belong to a
            // bumped tripod: keep drawing the court, but pause court-space tracking rather
            // than record positions through a possibly-dead fit.
            guard let fit = await self.publishObservationsAndCurrentFit(
                detections,
                time: frame.time,
                generation: generation
            ) else { return }
            let snapshot = await tracking.process(
                detections: detections,
                time: frame.time,
                calibration: fit
            )
            let mobility = await tracking.currentMobility()
            await self.applyCourtTracking(snapshot, mobility: mobility, frameTime: frame.time, generation: generation)
        }
    }

    private func applyCourtCalibration(
        _ output: CourtAutoCalibrationFeedOutput,
        tracking: CourtTrackingEngine,
        generation: Int
    ) async {
        // A session boundary invalidates this result: the camera may have moved while we
        // were inferring, and the cleared overlay state must not be repopulated.
        guard self.generation == generation else { return }
        state.courtFit = output.fit
        state.courtFitIsRechecking = output.isRecheckingHeldFit
        state.courtDebugLine = output.debugLine
        if let fit = output.fit {
            state.health.calibration = output.isRecheckingHeldFit
                ? .rechecking(fit.quality)
                : .locked(fit.quality)
        } else {
            state.health.calibration = .none
            state.tracking = nil
            state.health.trackingCoasting = false
            await tracking.reset()
        }
    }

    /// Publishes raw player observations (drawn while tracking hasn't locked) and returns
    /// the fit tracking may trust right now — nil during re-check or before a lock.
    private func publishObservationsAndCurrentFit(
        _ detections: [CourtPlayerDetection],
        time: TimeInterval,
        generation: Int
    ) -> CourtCalibrationFit? {
        guard self.generation == generation else { return nil }
        state.playerObservations = detections
        state.playerObservationTimeMs = Int((time * 1000).rounded())
        guard let fit = state.courtFit, !state.courtFitIsRechecking else { return nil }
        return fit
    }

    private func applyCourtTracking(
        _ snapshot: CourtTrackingSnapshot?,
        mobility: CourtMobilitySnapshot,
        frameTime: TimeInterval,
        generation: Int
    ) {
        // Re-check after the actor hops: a session boundary or newer calibration result
        // may have superseded the fit this snapshot was built from.
        guard self.generation == generation else { return }
        state.tracking = snapshot
        state.health.trackingCoasting = snapshot?.players.contains(where: \.isCoasting) ?? false
        state.mobility = mobility.isEmpty ? nil : mobility

        // Anchor cue times to the first frame after recording started, so a tapped cue seeks
        // the saved clip (whose t=0 is record start), not the capture-session start.
        if camera.isRecording, recordStartFrameTime == nil {
            recordStartFrameTime = frameTime
        }
        let cue = coaching.handleMobility(mobility, calibrationQuality: snapshot?.calibrationQuality)
        if let cue, camera.isRecording, let start = recordStartFrameTime {
            courtReviewCues.append(CourtReviewCue(
                videoTimeSeconds: Self.courtReviewVideoTime(frameTime: frameTime, recordStart: start),
                spokenText: cue.spokenText,
                conceptID: cue.conceptID,
                focusArea: cue.focusArea,
                isReinforcing: cue.isReinforcing
            ))
        }
    }

    /// Cue time relative to record start, clamped so a cue that fires on the first recorded
    /// frame reads as 0 rather than negative. `nonisolated` + pure for testability.
    nonisolated static func courtReviewVideoTime(frameTime: TimeInterval, recordStart: TimeInterval) -> TimeInterval {
        max(0, frameTime - recordStart)
    }

    /// Pure reduction of a pose event into overlay-facing state, so the full-body validity gate is
    /// unit-testable without a camera. Returns the pose to publish (`nil` hides the skeleton on a
    /// partial/absent body), the wrist point to append to the trail (`nil` to skip), and whether a
    /// full body is visible. See `PoseFrame.isFullBodyVisible`.
    struct PoseOverlayUpdate: Equatable {
        var pose: PoseFrame?
        var appendWrist: PlanarVector?
        var bodyVisible: Bool
    }

    nonisolated static func poseOverlayUpdate(for pose: PoseFrame, handedness: PlayerHandedness) -> PoseOverlayUpdate {
        guard pose.isFullBodyVisible else {
            // Partial/absent body (e.g. an arm filling the frame as the player reaches for the
            // phone): publish nothing so the overlay hides instead of drawing a confident-wrong
            // skeleton, and don't extend the wrist trail across the gap.
            return PoseOverlayUpdate(pose: nil, appendWrist: nil, bodyVisible: false)
        }
        return PoseOverlayUpdate(pose: pose, appendWrist: pose.point(handedness.racquetWrist), bodyVisible: true)
    }

    /// Clear everything derived from camera frames — a stopped session may restart with
    /// the phone at a different position or court, so no overlay state (and no in-flight
    /// detection result) may survive the boundary. The calibrator lock is reset for the
    /// same reason: a homography from the old placement projecting onto the new scene is
    /// exactly the "confidently wrong court" failure this pipeline exists to prevent.
    private func resetCourtSessionBoundary() {
        generation += 1
        state.playerObservations = []
        state.playerObservationTimeMs = 0
        state.tracking = nil
        state.mobility = nil
        state.courtFit = nil
        state.courtFitIsRechecking = false
        state.courtDebugLine = ""
        state.health.calibration = .none
        state.health.trackingCoasting = false
        coaching.resetMobilityBaseline()
        courtReviewCues = []
        recordStartFrameTime = nil
        guard let courtFeed, let courtTracking else { return }
        Task {
            await courtFeed.reset()
            await courtTracking.reset()
        }
    }

}
