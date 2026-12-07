import CoreGraphics
import Foundation

/// The calibration state the live overlay reads each frame. `.locked` carries the fit (which may be
/// `.full` or `.degraded`); `.rechecking` means a previously locked fit is being re-verified after
/// the re-check interval elapsed — `held` is the old fit, still the best thing to *draw* (no overlay
/// flicker) but possibly stale after a bumped tripod, so consumers that act on court coordinates
/// (player tracking) should pause rather than trust it; `.fallbackRequired` means auto-calibration
/// could not converge and the manual tap flow (`CalibrationView`) should drive the overlay instead.
enum CourtCalibrationState: Sendable, Equatable {
    case idle
    case warmingUp(framesSeen: Int)
    case locked(CourtCalibrationFit)
    case rechecking(held: CourtCalibrationFit)
    case fallbackRequired
}

/// A Court Lock as the calibrator holds it: `fit` is drawn and used for tracking, and is the
/// line-refined fit when the refiner accepted it; `network` is the network fit it came from.
/// Re-checks compare a fresh network fit with `network`, so the refiner's correction never reads
/// as camera movement.
private struct CourtLock: Sendable {
    var fit: CourtCalibrationFit
    var network: CourtHomography
}

/// A snapshot of the calibrator's last ingest, for the live debug HUD.
struct CalibratorDebug: Sendable {
    var state: CourtCalibrationState
    var rawKeypoints: Int
    var acceptedKeypoints: Int
    var medianLandmarks: Int
    var reprojErrorPx: Double
    /// What the line refiner did at the last lock or swap, if one has happened.
    var lineRefinement: CourtLineRefinement?
}

/// Drives automatic court calibration from on-device keypoints. The camera is fixed within a setup,
/// so the strategy is "converge once and lock": accumulate per-landmark pixel **medians** over a
/// warm-up (jitter-robust), fit a homography with the already-built `CourtHomographySolver`, and
/// lock once a good fit holds for K consecutive frames — then stop per-frame detection and only
/// re-check every few seconds (which handles a bumped tripod). It degrades gracefully: an absent
/// model or too-few keypoints yields `.fallbackRequired`, and the existing manual tap flow feeds the
/// *same* solver, so there is one homography path for manual and auto.
///
/// An `actor` so it can be driven from the capture pipeline's background delegate under Swift 6
/// strict concurrency without races on the accumulation state. It holds no Vision/Core ML types
/// itself — the detector is injected behind `CourtKeypointDetecting`, which makes the whole state
/// machine unit-testable with a fake. Timing is taken from `CameraFrame.time` (the recording
/// clock), so re-check behavior is deterministic and testable without a real clock.
actor CourtCalibrator {
    struct Configuration: Sendable {
        /// Frames of median accumulation before the first fit is attempted.
        var warmupFrames: Int
        /// Consecutive good fits required to lock.
        var lockHoldFrames: Int
        /// Seconds a lock is trusted before a cheap re-check resumes detection.
        var recheckInterval: TimeInterval
        /// Keypoints below this confidence are ignored. This is a *calibration-quality* gate,
        /// not just a motion-blur reject — a low bar (0.30) let occluded/degenerate frames weigh in
        /// as heavily as a clean gold frame, so it sits at ~0.5.
        var minimumKeypointConfidence: Double
        /// Consecutive re-check frames that can't see the court (occlusion / total loss) tolerated
        /// before abandoning a held lock for manual. This budget is burned only by occlusion,
        /// never by a plausible-but-shifted geometry (which swaps instead — see `recheckDivergence…`).
        var recheckFailureFramesBeforeFallback: Int
        /// Frames of median re-accumulation before a re-check attempts its first fit. Shorter than
        /// the initial `warmupFrames`: a re-check only needs to re-verify a known setup, and every
        /// re-warm frame extends the window in which a possibly-stale held fit is still served.
        var recheckWarmupFrames: Int
        /// Consecutive implausible/insufficient fits tolerated on the *initial* convergence path
        /// (staying `.warmingUp`) before giving up to manual — mirrors the re-check budget so one
        /// bad frame no longer flips straight to `.fallbackRequired` and oscillates.
        var initialFailureFramesBeforeFallback: Int
        /// Max gap (px) between a re-checked network fit and the network fit behind the held lock,
        /// over the floor points in view (`inViewDivergencePx`), for the two to be considered the
        /// *same* court. Within tolerance the re-check is a verification pass (keep the held lock,
        /// no tracking pause); beyond it, a genuine shift.
        var recheckAgreementTolerancePx: Double
        /// Consecutive plausible fits that diverge from the network fit behind the held lock
        /// required before swapping to the new geometry — sustained divergence, so a single noisy
        /// frame can't replace a good lock.
        var recheckDivergenceFramesBeforeSwap: Int
        /// Below this many median landmarks a re-check frame is treated as occlusion (pause,
        /// keep the held lock) rather than a geometry signal.
        var minimumRecheckLandmarks: Int
        /// Reject a per-landmark sample that jumps more than this (normalized 0…1 distance) from
        /// the landmark's running median once a stable cluster exists — an adjacent-court / off-court
        /// detection burst can't corrupt the median. `<= 0` disables temporal rejection.
        var temporalOutlierRejectionNormalized: Double

        init(
            warmupFrames: Int = 30,
            lockHoldFrames: Int = 5,
            recheckInterval: TimeInterval = 5,
            minimumKeypointConfidence: Double = 0.50,
            recheckFailureFramesBeforeFallback: Int = 15,
            recheckWarmupFrames: Int = 10,
            initialFailureFramesBeforeFallback: Int = 15,
            recheckAgreementTolerancePx: Double = 40,
            recheckDivergenceFramesBeforeSwap: Int = 3,
            minimumRecheckLandmarks: Int = CalibrationData.minimumDegradedVisibleLandmarks,
            temporalOutlierRejectionNormalized: Double = 0.2
        ) {
            self.warmupFrames = warmupFrames
            self.lockHoldFrames = lockHoldFrames
            self.recheckInterval = recheckInterval
            self.minimumKeypointConfidence = minimumKeypointConfidence
            self.recheckFailureFramesBeforeFallback = recheckFailureFramesBeforeFallback
            self.recheckWarmupFrames = recheckWarmupFrames
            self.initialFailureFramesBeforeFallback = initialFailureFramesBeforeFallback
            self.recheckAgreementTolerancePx = recheckAgreementTolerancePx
            self.recheckDivergenceFramesBeforeSwap = recheckDivergenceFramesBeforeSwap
            self.minimumRecheckLandmarks = minimumRecheckLandmarks
            self.temporalOutlierRejectionNormalized = temporalOutlierRejectionNormalized
        }
    }

    private let detector: any CourtKeypointDetecting
    private let refiner: any CourtFitRefining
    private let configuration: Configuration
    /// Frame copies for the line refiner's median, kept while detection runs and released at a lock.
    private var lineFrames = CourtLineFrames()
    private var lastLineRefinement: CourtLineRefinement?

    private var samplesX: [CalibrationLandmark: [Double]] = [:]
    private var samplesY: [CalibrationLandmark: [Double]] = [:]
    private var framesSeen = 0
    private var consecutiveGoodFits = 0
    private var state: CourtCalibrationState = .idle
    private var lockedAt: TimeInterval = 0
    /// The current Court Lock: nil before the first lock and after a fallback.
    private var lock: CourtLock?
    /// From the start of a re-check until it confirms or swaps `lock`.
    private var isRechecking = false
    /// Consecutive re-check frames that couldn't see the court (occlusion / loss).
    private var consecutiveOcclusionFrames = 0
    /// Consecutive plausible re-check fits that diverge from the lock's network fit (sustained → swap).
    private var consecutiveDivergentFits = 0
    /// Consecutive non-lockable fits on the initial convergence path.
    private var consecutiveInitialFailures = 0

    /// First samples always seed a landmark's baseline; only once a cluster exists does temporal
    /// outlier rejection kick in.
    private let temporalOutlierMinSamples = 8

    // Diagnostics surfaced to the live debug HUD.
    private var lastRawKeypoints = 0
    private var lastAcceptedKeypoints = 0
    private var lastMedianLandmarks = 0
    private var lastReprojErrorPx = -1.0

    /// Cap per-landmark samples so a long-running session does not grow unbounded; the median of a
    /// trailing window stays jitter-robust.
    private let maxSamplesPerLandmark = 120

    init(
        detector: any CourtKeypointDetecting,
        refiner: any CourtFitRefining = CourtLineRefiner(),
        configuration: Configuration = Configuration()
    ) {
        self.detector = detector
        self.refiner = refiner
        self.configuration = configuration
    }

    func currentState() -> CourtCalibrationState { state }

    /// Forget everything — accumulation, lock, held re-check fit, and HUD diagnostics. Called at
    /// session boundaries (stop / landscape gate): the camera may be physically repositioned while
    /// stopped, so a lock from the old placement must never survive into the next session.
    func reset() {
        clearAccumulation()
        lock = nil
        isRechecking = false
        consecutiveInitialFailures = 0
        lockedAt = 0
        state = .idle
        lastRawKeypoints = 0
        lastAcceptedKeypoints = 0
        lastMedianLandmarks = 0
        lastReprojErrorPx = -1
        lastLineRefinement = nil
    }

    /// A snapshot of the last ingest, for the live debug HUD.
    func debugSnapshot() -> CalibratorDebug {
        CalibratorDebug(
            state: state,
            rawKeypoints: lastRawKeypoints,
            acceptedKeypoints: lastAcceptedKeypoints,
            medianLandmarks: lastMedianLandmarks,
            reprojErrorPx: lastReprojErrorPx,
            lineRefinement: lastLineRefinement
        )
    }

    /// Feed one live frame plus its pixel `sourceSize`, and get back the calibration state to drive
    /// the overlay. `sourceSize` de-normalizes the detector's 0...1 keypoints into pixel
    /// `CourtPoint`s, which is what `CourtHomographySolver.fit` expects.
    func ingest(_ frame: CameraFrame, sourceSize: CGSize) async -> CourtCalibrationState {
        // While locked and inside the trust window, skip detection entirely.
        if lock != nil, !isRechecking {
            if frame.time - lockedAt < configuration.recheckInterval {
                return state
            }
            // The trust window elapsed: begin a re-check. This is *verification*, not a fresh
            // convergence — keep the held lock and only pause tracking / swap once the evidence
            // actually says the tripod moved.
            clearAccumulation()
            isRechecking = true
        }

        let observation = try? await detector.detect(in: frame)
        accumulate(observation)
        framesSeen += 1
        lineFrames.offer(frame)

        if let lock {
            return recheck(lock, frame: frame, sourceSize: sourceSize)
        }
        return initialConverge(frame: frame, sourceSize: sourceSize)
    }

    // MARK: - Initial convergence

    private func initialConverge(frame: CameraFrame, sourceSize: CGSize) -> CourtCalibrationState {
        if framesSeen < configuration.warmupFrames {
            state = .warmingUp(framesSeen: framesSeen)
            return state
        }
        guard let fit = lockableFit(sourceSize: sourceSize) else {
            // Tolerate a budget of implausible/insufficient fits, staying `.warmingUp`, before
            // giving up to manual — one bad frame no longer flips straight to fallback and oscillates.
            lastReprojErrorPx = -1
            consecutiveGoodFits = 0
            consecutiveInitialFailures += 1
            state = consecutiveInitialFailures >= configuration.initialFailureFramesBeforeFallback
                ? .fallbackRequired
                : .warmingUp(framesSeen: framesSeen)
            return state
        }
        lastReprojErrorPx = fit.reprojectionErrorPx
        consecutiveInitialFailures = 0
        consecutiveGoodFits += 1
        if consecutiveGoodFits >= configuration.lockHoldFrames {
            takeLock(fit, at: frame.time, sourceSize: sourceSize)
        } else {
            state = .warmingUp(framesSeen: framesSeen)
        }
        return state
    }

    // MARK: - Re-check (verification of an existing lock)

    private func recheck(
        _ lock: CourtLock,
        frame: CameraFrame,
        sourceSize: CGSize
    ) -> CourtCalibrationState {
        let held = lock.fit
        // During the short re-warm the tripod is almost always still, so keep serving the held
        // lock as *trusted* (tracking continues) rather than blindly pausing every re-check cycle.
        if framesSeen < configuration.recheckWarmupFrames {
            state = .locked(held)
            return state
        }

        let medianPx = medians(sourceSize: sourceSize)
        lastMedianLandmarks = medianPx.count

        // Too few landmarks == occlusion, not a geometry shift. Keep the held lock (pausing
        // tracking) and burn only the occlusion budget; a plausible-but-shifted fit is handled below.
        guard medianPx.count >= configuration.minimumRecheckLandmarks,
              let candidate = lockableFit(sourceSize: sourceSize) else {
            return handleRecheckOcclusion(held: held)
        }

        // Network fit against network fit: the held fit may be line-refined, and refinement can
        // move it further than the tolerance on a still camera.
        let divergence = Self.inViewDivergencePx(candidate.homography, from: lock.network, sourceSize: sourceSize)
        lastReprojErrorPx = candidate.reprojectionErrorPx
        consecutiveOcclusionFrames = 0

        if divergence <= configuration.recheckAgreementTolerancePx {
            // Verification pass: the camera has not moved. Keep the held fit (no overlay jitter,
            // no second refinement), refresh the trust window, and never pause tracking.
            consecutiveDivergentFits = 0
            lockedAt = frame.time
            isRechecking = false
            clearAccumulation()
            state = .locked(held)
            return state
        }

        // Genuine shift: require sustained divergence before replacing a good lock.
        consecutiveDivergentFits += 1
        if consecutiveDivergentFits >= configuration.recheckDivergenceFramesBeforeSwap {
            takeLock(candidate, at: frame.time, sourceSize: sourceSize)
            clearAccumulation()
        } else {
            // Pause tracking (draw the held fit) while we confirm the divergence is real.
            state = .rechecking(held: held)
        }
        return state
    }

    private func handleRecheckOcclusion(held: CourtCalibrationFit) -> CourtCalibrationState {
        lastReprojErrorPx = -1
        consecutiveDivergentFits = 0
        consecutiveOcclusionFrames += 1
        if consecutiveOcclusionFrames >= configuration.recheckFailureFramesBeforeFallback {
            // Sustained inability to see the court (camera moved to a wall, bag over the lens):
            // stop serving a lock we can no longer verify.
            lock = nil
            isRechecking = false
            state = .fallbackRequired
            return state
        }
        state = .rechecking(held: held)
        return state
    }

    /// A fit good enough to *auto*-lock: full landmark coverage (a 4-point/degraded fit is too
    /// easily faked by glass mullions), landmark cloud plausible for a squash floor, and an
    /// absolute-geometry-sane projection (not swimming up the glass past the horizon).
    private func lockableFit(sourceSize: CGSize) -> CourtCalibrationFit? {
        let medianPx = medians(sourceSize: sourceSize)
        lastMedianLandmarks = medianPx.count
        guard let fit = CourtHomographySolver.fit(landmarksPx: medianPx), fit.quality == .full else {
            return nil
        }
        let inlierPx = Dictionary(uniqueKeysWithValues: fit.inliers.compactMap { landmark in
            medianPx[landmark].map { (landmark, $0) }
        })
        guard CourtLandmarkPlausibility.isPlausible(landmarksPx: inlierPx, sourceSize: sourceSize),
              fit.homography.projectsPlausibleCourt() else {
            return nil
        }
        return fit
    }

    /// Locks on `network`, line-refined when the refiner accepts, and keeps `network` for re-checks.
    /// Reads the frame copies, so call it before `clearAccumulation()`.
    private func takeLock(_ network: CourtCalibrationFit, at time: TimeInterval, sourceSize: CGSize) {
        let fit = refinedLock(network, sourceSize: sourceSize)
        lock = CourtLock(fit: fit, network: network.homography)
        lockedAt = time
        isRechecking = false
        state = .locked(fit)
    }

    /// `fit` with its homography refined against the court lines in the median of the frame
    /// copies, or `fit` unchanged when there are too few copies or the refiner rejects its refit.
    /// Releases the copies either way.
    private func refinedLock(_ fit: CourtCalibrationFit, sourceSize: CGSize) -> CourtCalibrationFit {
        let frameCount = lineFrames.count
        let median = lineFrames.median()
        lineFrames.removeAll()
        guard let median, median.width == Int(sourceSize.width), median.height == Int(sourceSize.height) else {
            lastLineRefinement = CourtLineRefinement(
                input: fit.homography,
                homography: fit.homography,
                accepted: false,
                reason: median == nil ? "\(frameCount) frames" : "frame size differs from the fit's"
            )
            return fit
        }
        let refinement = refiner.refine(fit.homography, in: median)
        lastLineRefinement = refinement
        var refined = fit
        refined.homography = refinement.homography
        return refined
    }

    /// Floor points where two fits are compared: a 5 x 9 grid over the whole court, in metres.
    /// `DIVERGENCE_GRID_M` in `training/court/eval_court.py` holds the same grid.
    private static let divergenceGridM: [SIMD2<Double>] = (0..<5).flatMap { i in
        (0..<9).map { j in
            SIMD2(Double(SquashCourtGeometry.courtWidthM) * Double(i) / 4,
                  Double(SquashCourtGeometry.courtLengthM) * Double(j) / 8)
        }
    }

    /// The largest gap (px) between two fits over the floor points `held` puts inside the
    /// `sourceSize` frame: how far apart the two fits place the court the camera can see.
    ///
    /// Points outside the frame are left out. When the camera sits close behind the back wall,
    /// the back corners project far outside the image, where 2 px of landmark jitter moves them
    /// by hundreds of pixels on a still camera. Returns infinity when no grid point is in view:
    /// the held fit then places no floor where the detector looks, so agreement cannot be shown
    /// and the re-check counts it as divergence.
    static func inViewDivergencePx(
        _ candidate: CourtHomography,
        from held: CourtHomography,
        sourceSize: CGSize
    ) -> Double {
        let width = Double(sourceSize.width), height = Double(sourceSize.height)
        var largest: Double?
        for point in divergenceGridM {
            let ph = held.pixel(forCourtMeters: point)
            guard (0...width).contains(ph.x), (0...height).contains(ph.y) else { continue }
            let pc = candidate.pixel(forCourtMeters: point)
            let dx = pc.x - ph.x, dy = pc.y - ph.y
            largest = max(largest ?? 0, (dx * dx + dy * dy).squareRoot())
        }
        return largest ?? .infinity
    }

    // MARK: - Accumulation

    private func accumulate(_ observation: CourtKeypointObservation?) {
        lastRawKeypoints = observation?.keypoints.count ?? 0
        guard let observation else { lastAcceptedKeypoints = 0; return }
        lastAcceptedKeypoints = observation.keypoints.values
            .filter { $0.confidence >= configuration.minimumKeypointConfidence }.count
        for (landmark, keypoint) in observation.keypoints
        where keypoint.confidence >= configuration.minimumKeypointConfidence {
            var xs = samplesX[landmark] ?? []
            var ys = samplesY[landmark] ?? []
            // Once a stable cluster exists, veto a sample that jumps far from the landmark's
            // running median — an adjacent-court / off-court detection burst (or a keypoint that
            // hopped onto an occluding player) can't drag the median off the real floor point.
            if configuration.temporalOutlierRejectionNormalized > 0, xs.count >= temporalOutlierMinSamples {
                let dx = keypoint.position.x - median(xs)
                let dy = keypoint.position.y - median(ys)
                if (dx * dx + dy * dy).squareRoot() > configuration.temporalOutlierRejectionNormalized {
                    continue
                }
            }
            xs.append(keypoint.position.x)
            ys.append(keypoint.position.y)
            if xs.count > maxSamplesPerLandmark { xs.removeFirst(xs.count - maxSamplesPerLandmark) }
            if ys.count > maxSamplesPerLandmark { ys.removeFirst(ys.count - maxSamplesPerLandmark) }
            samplesX[landmark] = xs
            samplesY[landmark] = ys
        }
    }

    /// De-normalize the per-landmark median (normalized 0...1) into pixel `CourtPoint`s.
    private func medians(sourceSize: CGSize) -> [CalibrationLandmark: CourtPoint] {
        var out: [CalibrationLandmark: CourtPoint] = [:]
        for landmark in CalibrationLandmark.allCases {
            guard let xs = samplesX[landmark], let ys = samplesY[landmark],
                  !xs.isEmpty, !ys.isEmpty else { continue }
            out[landmark] = CourtPoint(
                x: median(xs) * Double(sourceSize.width),
                y: median(ys) * Double(sourceSize.height)
            )
        }
        return out
    }

    private func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 0 {
            return (sorted[mid - 1] + sorted[mid]) / 2
        }
        return sorted[mid]
    }

    private func clearAccumulation() {
        samplesX.removeAll()
        samplesY.removeAll()
        framesSeen = 0
        consecutiveGoodFits = 0
        consecutiveOcclusionFrames = 0
        consecutiveDivergentFits = 0
        lineFrames.removeAll()
    }
}

/// Conservative guardrail for the auto detector: the homography solver can fit any internally
/// consistent point set, including model hallucinations. Before the state machine locks, require
/// the observed landmark cloud to look like a visible squash floor from a behind-glass view.
enum CourtLandmarkPlausibility {
    static func isPlausible(landmarksPx: [CalibrationLandmark: CourtPoint], sourceSize: CGSize) -> Bool {
        guard landmarksPx.count >= CalibrationData.minimumDegradedVisibleLandmarks else { return false }
        guard hasEnoughImageSpread(landmarksPx, sourceSize: sourceSize) else { return false }
        guard orderedLeftToRight(landmarksPx) else { return false }
        guard orderedFrontToBack(landmarksPx, sourceSize: sourceSize) else { return false }
        return true
    }

    private static func hasEnoughImageSpread(
        _ landmarksPx: [CalibrationLandmark: CourtPoint],
        sourceSize: CGSize
    ) -> Bool {
        let xs = landmarksPx.values.map(\.x)
        let ys = landmarksPx.values.map(\.y)
        guard let minX = xs.min(), let maxX = xs.max(), let minY = ys.min(), let maxY = ys.max() else {
            return false
        }
        let minWidth = min(max(Double(sourceSize.width) * 0.18, 120), 360)
        let minHeight = min(max(Double(sourceSize.height) * 0.10, 80), 180)
        return (maxX - minX) >= minWidth && (maxY - minY) >= minHeight
    }

    private static func orderedLeftToRight(_ landmarksPx: [CalibrationLandmark: CourtPoint]) -> Bool {
        ordered(landmarksPx, [.frontLeft, .frontRight]) &&
            ordered(landmarksPx, [.shortLeftWall, .shortLeftOuter, .tPoint, .shortRightOuter, .shortRightWall]) &&
            ordered(landmarksPx, [.serviceLeftRear, .serviceCenterRear, .serviceRightRear])
    }

    private static func orderedFrontToBack(
        _ landmarksPx: [CalibrationLandmark: CourtPoint],
        sourceSize: CGSize
    ) -> Bool {
        guard let frontY = averageY(landmarksPx, [.frontLeft, .frontRight]),
              let shortY = averageY(landmarksPx, [.shortLeftWall, .shortLeftOuter, .tPoint, .shortRightOuter, .shortRightWall]),
              let serviceY = averageY(landmarksPx, [.serviceLeftRear, .serviceCenterRear, .serviceRightRear]) else {
            return true
        }
        let tolerance = max(Double(sourceSize.height) * 0.03, 12)
        return frontY < shortY + tolerance && shortY < serviceY + tolerance
    }

    private static func ordered(
        _ landmarksPx: [CalibrationLandmark: CourtPoint],
        _ landmarks: [CalibrationLandmark]
    ) -> Bool {
        let visible = landmarks.compactMap { landmark in landmarksPx[landmark]?.x }
        guard visible.count >= 2 else { return true }
        for index in 1..<visible.count where visible[index - 1] >= visible[index] {
            return false
        }
        return true
    }

    private static func averageY(
        _ landmarksPx: [CalibrationLandmark: CourtPoint],
        _ landmarks: [CalibrationLandmark]
    ) -> Double? {
        let values = landmarks.compactMap { landmarksPx[$0]?.y }
        guard values.count >= 2 else { return nil }
        return values.reduce(0, +) / Double(values.count)
    }
}
