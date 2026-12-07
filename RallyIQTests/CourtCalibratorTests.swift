import XCTest
import simd
import CoreGraphics
import ImageIO
@testable import RallyIQ

/// Tests the `CourtCalibrator` state machine (warm-up median accumulation, lock after K consecutive
/// good fits, detection halts once locked, graceful degrade/fallback, and re-check after a bumped
/// tripod) with a fake detector. The homography math itself is already proven in
/// `CourtHomographyTests` — these tests do not re-prove it; they feed synthetic *normalized*
/// keypoints (as the real detector emits) and assert the calibrator's behavior.
final class CourtCalibratorTests: XCTestCase {
    // A ground-truth court->pixel homography, same family as CourtHomographyTests.
    private let trueH = simd_double3x3(columns: (
        SIMD3<Double>(175, 10, 0),
        SIMD3<Double>(5, 80, 0.012),
        SIMD3<Double>(400, 200, 1)
    ))
    // A clearly different homography (shifted origin) for the bumped-tripod re-check test.
    private let shiftedH = simd_double3x3(columns: (
        SIMD3<Double>(175, 10, 0),
        SIMD3<Double>(5, 80, 0.012),
        SIMD3<Double>(600, 300, 1)
    ))
    // A self-consistent but physically implausible "court" collapsed into a tiny cluster.
    private let clusteredH = simd_double3x3(columns: (
        SIMD3<Double>(8, 0, 0),
        SIMD3<Double>(1, 4, 0),
        SIMD3<Double>(500, 500, 1)
    ))
    // A camera 0.3 m behind the back wall, 1.3 m up, tilted 18° down, focal 1200 px: all ten
    // landmarks are in the 1920x1080 frame, but the back corners project to y ≈ 2538, about
    // 1,460 px below it, and thousands of pixels to either side.
    private let closeBehindBackWallH = simd_double3x3(columns: (
        SIMD3<Double>(120.4839, 0, 0),
        SIMD3<Double>(-91.6696, -14.3326, -0.0955),
        SIMD3<Double>(574.4516, 314.7859, 1)
    ))
    private let sourceSize = CGSize(width: 1920, height: 1080)

    private func project(_ court: SIMD2<Double>, using h: simd_double3x3) -> CourtPoint {
        let v = h * SIMD3<Double>(court.x, court.y, 1)
        return CourtPoint(x: v.x / v.z, y: v.y / v.z)
    }

    /// Deterministic ±~1 px pseudo-noise (seeded LCG), reproducible across runs.
    private func makeNoise() -> () -> Double {
        var seed: UInt64 = 0x9E3779B97F4A7C15
        return {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Double(seed >> 33) / Double(1 << 31) - 1.0
        }
    }

    /// A normalized court-keypoint observation: project each landmark to pixels through `h`, then
    /// normalize by `sourceSize` (the convention the real detector emits). `outlier` replaces a
    /// landmark's position with a wildly wrong normalized point.
    private func observation(
        using h: simd_double3x3,
        landmarks: [CalibrationLandmark] = CalibrationLandmark.allCases,
        noise: (() -> Double)? = nil,
        outlier: CalibrationLandmark? = nil,
        confidence: Double = 0.9
    ) -> CourtKeypointObservation {
        var keypoints: [CalibrationLandmark: CourtKeypoint] = [:]
        for landmark in landmarks {
            guard let meters = SquashCourtGeometry.courtMeters(for: landmark) else { continue }
            if landmark == outlier {
                keypoints[landmark] = CourtKeypoint(position: PlanarVector(x: 0.02, y: 0.97), confidence: confidence)
                continue
            }
            var px = project(SIMD2(Double(meters.x), Double(meters.y)), using: h)
            if let noise { px = CourtPoint(x: px.x + noise(), y: px.y + noise()) }
            keypoints[landmark] = CourtKeypoint(
                position: PlanarVector(x: px.x / Double(sourceSize.width), y: px.y / Double(sourceSize.height)),
                confidence: confidence
            )
        }
        return CourtKeypointObservation(keypoints: keypoints)
    }

    private func frame(at time: TimeInterval) -> CameraFrame {
        CameraFrame(pixelBuffer: makeTestPixelBuffer(), time: time, orientation: .up)
    }

    /// Unwraps the drawable fit: a fresh lock or the held fit of an in-flight re-check (which the
    /// overlay keeps rendering so it never flickers while the calibrator re-verifies).
    private func quality(of state: CourtCalibrationState) -> CalibrationQuality? {
        fit(of: state)?.quality
    }

    private func fit(of state: CourtCalibrationState) -> CourtCalibrationFit? {
        switch state {
        case .locked(let fit): return fit
        case .rechecking(let held): return held
        case .idle, .warmingUp, .fallbackRequired: return nil
        }
    }

    func testInitialStateIsIdle() async {
        let calibrator = CourtCalibrator(detector: FakeCourtKeypointDetector(returning: nil))
        let state = await calibrator.currentState()
        XCTAssertEqual(state, .idle)
    }

    func testLocksOnFullFitHeldKConsecutiveFramesThenHaltsDetection() async {
        let fake = FakeCourtKeypointDetector(returning: observation(using: trueH))
        let calibrator = CourtCalibrator(
            detector: fake,
            configuration: .init(warmupFrames: 3, lockHoldFrames: 2, recheckInterval: 5)
        )

        // Warm-up: frames 1 & 2 report progress, not yet fitting.
        if case .warmingUp(let n) = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize) {
            XCTAssertEqual(n, 1)
        } else { XCTFail("expected warmingUp(1)") }
        _ = await calibrator.ingest(frame(at: 0.1), sourceSize: sourceSize)

        // Frame 3 fits once (1 of K); frame 4 reaches K consecutive full fits -> locks.
        let third = await calibrator.ingest(frame(at: 0.2), sourceSize: sourceSize)
        XCTAssertNil(fit(of: third), "should not lock after a single good fit (K = 2)")
        let fourth = await calibrator.ingest(frame(at: 0.3), sourceSize: sourceSize)
        XCTAssertEqual(quality(of: fourth), .full, "locks once 2 consecutive full fits land")

        let callsAtLock = await fake.callCount
        XCTAssertEqual(callsAtLock, 4)

        // Within the re-check window, detection halts: state stays locked, no new detect calls.
        let afterLock = await calibrator.ingest(frame(at: 0.4), sourceSize: sourceSize)
        XCTAssertEqual(quality(of: afterLock), .full)
        _ = await calibrator.ingest(frame(at: 0.6), sourceSize: sourceSize)
        let callsAfter = await fake.callCount
        XCTAssertEqual(callsAfter, callsAtLock, "per-frame detection must stop after lock")
    }

    func testWarmupMedianIsRobustToOutlierFrames() async {
        // 10 frames: 8 clean (small noise) + 2 with a grossly wrong t_point. The per-landmark
        // median over frames must reject the 2 outliers, yielding a clean .full fit.
        let noise = makeNoise()
        var queue: [CourtKeypointObservation?] = []
        for index in 0..<10 {
            let isOutlierFrame = (index == 3 || index == 7)
            queue.append(observation(using: trueH, noise: noise, outlier: isOutlierFrame ? .tPoint : nil))
        }
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(queue: queue),
            configuration: .init(warmupFrames: 10, lockHoldFrames: 1, recheckInterval: 100)
        )

        var state: CourtCalibrationState = .idle
        for index in 0..<10 {
            state = await calibrator.ingest(frame(at: Double(index) * 0.1), sourceSize: sourceSize)
        }

        XCTAssertEqual(quality(of: state), .full, "median should reject the 2 outlier frames")
        let fit = self.fit(of: state)
        XCTAssertNotNil(fit)
        // A clean fit also proves de-normalization (normalized 0...1 * sourceSize -> pixels); a
        // missing multiply would blow the 80px reprojection gate.
        XCTAssertLessThan(fit?.reprojectionErrorPx ?? .greatestFiniteMagnitude, 3.0)
    }

    func testDegradedFitDoesNotAutoLock() async {
        // A 5-landmark (degraded) fit is too easily faked by glass mullions, so auto-lock now
        // requires .full coverage. A degraded fit stays in warm-up (does not lock) until the budget.
        let visible: [CalibrationLandmark] = [.frontLeft, .frontRight, .tPoint, .serviceLeftRear, .serviceRightRear]
        let fake = FakeCourtKeypointDetector(returning: observation(using: trueH, landmarks: visible))
        let calibrator = CourtCalibrator(
            detector: fake,
            configuration: .init(
                warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100,
                initialFailureFramesBeforeFallback: 5
            )
        )

        _ = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let state = await calibrator.ingest(frame(at: 0.1), sourceSize: sourceSize)
        XCTAssertNil(fit(of: state), "a 5-landmark degraded fit must not auto-lock")
        guard case .warmingUp = state else {
            return XCTFail("expected .warmingUp under budget, got \(state)")
        }
    }

    func testImplausibleClusteredFullFitFallsBackToManual() async {
        // A hallucinated court can be internally self-consistent enough for a low-error homography.
        // It still should not lock if all 10 landmarks are collapsed into a tiny image cluster.
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: clusteredH)),
            configuration: .init(
                warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100,
                initialFailureFramesBeforeFallback: 1
            )
        )

        _ = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let state = await calibrator.ingest(frame(at: 0.1), sourceSize: sourceSize)
        XCTAssertEqual(state, .fallbackRequired)
    }

    func testPersistentSingleBadLandmarkStillLocksAfterOutlierRejection() async {
        // The plausibility gate should run after the homography solver's outlier rejection, not
        // before it. A persistently bad t_point must be dropped by the solver instead of forcing
        // manual fallback when the other 9 landmarks define a plausible court.
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: trueH, outlier: .tPoint)),
            configuration: .init(warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100)
        )

        _ = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let state = await calibrator.ingest(frame(at: 0.1), sourceSize: sourceSize)
        XCTAssertEqual(quality(of: state), .full)
        XCTAssertFalse(fit(of: state)?.inliers.contains(.tPoint) ?? true)
    }

    func testInsufficientKeypointsFallBackToManual() async {
        // Fewer than 4 landmarks -> solver returns nil -> manual fallback.
        let visible: [CalibrationLandmark] = [.frontLeft, .frontRight, .tPoint]
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: trueH, landmarks: visible)),
            configuration: .init(
                warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100,
                initialFailureFramesBeforeFallback: 1
            )
        )

        _ = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let state = await calibrator.ingest(frame(at: 0.1), sourceSize: sourceSize)
        XCTAssertEqual(state, .fallbackRequired)
    }

    func testGracefulNilDetectorNeverLocks() async {
        // Absent model -> detector returns nil every frame -> never locks (shippable-now safety).
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: nil),
            configuration: .init(
                warmupFrames: 2, lockHoldFrames: 1, recheckInterval: 100,
                initialFailureFramesBeforeFallback: 1
            )
        )

        var states: [CourtCalibrationState] = []
        for index in 0..<5 {
            states.append(await calibrator.ingest(frame(at: Double(index) * 0.1), sourceSize: sourceSize))
        }
        XCTAssertFalse(states.contains { if case .locked = $0 { return true } else { return false } })
        XCTAssertEqual(states.last, .fallbackRequired)
    }

    func testRecheckSwapsToShiftedCourtOnlyAfterSustainedDivergence() async {
        // A re-check is verification, not a fresh convergence. A bumped tripod (court B) must
        // show SUSTAINED divergence from the held lock before it replaces it — a single divergent
        // frame keeps drawing the held fit (.rechecking) so one noisy frame can't overwrite a good
        // lock.
        let fake = FakeCourtKeypointDetector(queue: [
            observation(using: trueH),     // frame 0.0 -> lock A
            observation(using: shiftedH),  // frame 1.5 -> divergent 1 (still held, .rechecking)
            observation(using: shiftedH),  // frame 1.6 -> divergent 2 -> swap to B
        ])
        let calibrator = CourtCalibrator(
            detector: fake,
            configuration: .init(
                warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0,
                recheckWarmupFrames: 1, recheckDivergenceFramesBeforeSwap: 2
            )
        )

        let lockA = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let fitA = try? XCTUnwrap(fit(of: lockA))

        // Within the window: detection halts, fit unchanged.
        let held = await calibrator.ingest(frame(at: 0.5), sourceSize: sourceSize)
        XCTAssertEqual(fit(of: held)?.homography, fitA?.homography)
        let callsHeld = await fake.callCount
        XCTAssertEqual(callsHeld, 1, "no detection while locked within the window")

        // First divergent re-check frame: keep drawing the held fit, do not swap yet.
        let firstDivergent = await calibrator.ingest(frame(at: 1.5), sourceSize: sourceSize)
        guard case .rechecking(let stillHeld) = firstDivergent else {
            return XCTFail("expected .rechecking on the first divergent frame, got \(firstDivergent)")
        }
        XCTAssertEqual(stillHeld.homography, fitA?.homography)

        // Sustained divergence: now swap to the shifted court.
        let lockB = await calibrator.ingest(frame(at: 1.6), sourceSize: sourceSize)
        XCTAssertEqual(quality(of: lockB), .full)

        let tCourt = SIMD2(Double(SquashCourtGeometry.tPointM.x), Double(SquashCourtGeometry.tPointM.y))
        let pA = fitA?.homography.pixel(forCourtMeters: tCourt)
        let pB = fit(of: lockB)?.homography.pixel(forCourtMeters: tCourt)
        let dx = (pA?.x ?? 0) - (pB?.x ?? 0)
        let dy = (pA?.y ?? 0) - (pB?.y ?? 0)
        XCTAssertGreaterThan((dx * dx + dy * dy).squareRoot(), 50, "re-locked on a genuinely different court")
    }

    func testStillTripodRecheckStaysLockedWithoutPausing() async {
        // On a still tripod the periodic re-check must NOT freeze tracking. The re-checked
        // fit agrees with the held lock, so the calibrator stays `.locked` (never `.rechecking`) and
        // simply refreshes the trust window.
        let fake = FakeCourtKeypointDetector(returning: observation(using: trueH))
        let calibrator = CourtCalibrator(
            detector: fake,
            configuration: .init(
                warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0, recheckWarmupFrames: 1
            )
        )

        let lockA = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let fitA = try? XCTUnwrap(fit(of: lockA))

        // Past the interval: the re-check runs (detection resumes) but agrees -> stays locked.
        let reverified = await calibrator.ingest(frame(at: 1.5), sourceSize: sourceSize)
        guard case .locked(let stillA) = reverified else {
            return XCTFail("still tripod must stay .locked, got \(reverified)")
        }
        XCTAssertEqual(stillA.homography, fitA?.homography, "keeps the verified fit, no jitter")
        let callsAfterRecheck = await fake.callCount
        XCTAssertEqual(callsAfterRecheck, 2, "the re-check did run a detection")

        // Trust window refreshed from 1.5: the next in-window frame halts detection again.
        _ = await calibrator.ingest(frame(at: 1.6), sourceSize: sourceSize)
        let callsInWindow = await fake.callCount
        XCTAssertEqual(callsInWindow, 2, "trust window refreshed after a passing re-check")
    }

    func testStillCameraCloseBehindBackWallPassesEveryRecheckDespiteLandmarkJitter() async {
        // Close behind the back wall, 2 px of landmark jitter swings the far-off-frame back
        // corners by hundreds of pixels while the court in view moves by a few. A still camera
        // must pass every re-check: never pause tracking, never swap the held fit.
        let backCorner = project(SIMD2(0, Double(SquashCourtGeometry.courtLengthM)), using: closeBehindBackWallH)
        XCTAssertGreaterThan(backCorner.y - sourceSize.height, 1000, "fixture: back corners far below the frame")

        let recheckCycles = 6
        let jitter = makeNoise()
        let queue = [observation(using: closeBehindBackWallH)]
            + (0..<recheckCycles).map { _ in observation(using: closeBehindBackWallH, noise: { 2 * jitter() }) }
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(queue: queue),
            configuration: .init(warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0, recheckWarmupFrames: 1)
        )

        let lock = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        guard case .locked(let held) = lock else { return XCTFail("expected a lock, got \(lock)") }

        for cycle in 1...recheckCycles {
            let state = await calibrator.ingest(frame(at: Double(cycle) * 1.5), sourceSize: sourceSize)
            guard case .locked(let fit) = state else {
                return XCTFail("re-check \(cycle) on a still camera must stay .locked, got \(state)")
            }
            XCTAssertEqual(fit.homography, held.homography, "re-check \(cycle) swapped the held fit")
        }
    }

    func testCloseBehindBackWallCameraShiftIsSwappedAfterSustainedDivergence() async {
        // A real bump moves the visible court by 60 px, past the 40 px tolerance. It must still
        // pause tracking and then swap after the sustained-divergence count.
        let shift = simd_double3x3(columns: (SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(48, 36, 1)))
        let shiftedH = shift * closeBehindBackWallH
        let swapAfter = CourtCalibrator.Configuration().recheckDivergenceFramesBeforeSwap
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(queue: [observation(using: closeBehindBackWallH)]
                + Array(repeating: observation(using: shiftedH), count: swapAfter)),
            configuration: .init(warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 1.0, recheckWarmupFrames: 1)
        )

        let lock = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        guard case .locked(let held) = lock else { return XCTFail("expected a lock, got \(lock)") }

        for index in 1..<swapAfter {
            let state = await calibrator.ingest(frame(at: 1.5 + Double(index) * 0.1), sourceSize: sourceSize)
            XCTAssertEqual(state, .rechecking(held: held), "divergent frame \(index) pauses on the held fit")
        }
        let swapped = await calibrator.ingest(frame(at: 1.5 + Double(swapAfter) * 0.1), sourceSize: sourceSize)
        guard case .locked(let fit) = swapped else { return XCTFail("expected a swap, got \(swapped)") }
        let tCourt = SIMD2(Double(SquashCourtGeometry.tPointM.x), Double(SquashCourtGeometry.tPointM.y))
        let moved = fit.homography.pixel(forCourtMeters: tCourt)
        let expected = project(tCourt, using: shiftedH)
        XCTAssertEqual(moved.x, expected.x, accuracy: 1)
        XCTAssertEqual(moved.y, expected.y, accuracy: 1)
    }

    func testDivergenceIsInfiniteWhenTheHeldCourtIsOutOfView() {
        // No floor point of the held fit lands in the frame, so agreement cannot be shown.
        let offFrame = CourtHomography(courtToPixel: simd_double3x3(columns: (
            SIMD3(175, 10, 0), SIMD3(5, 80, 0.012), SIMD3(5000, 200, 1)
        )))
        XCTAssertEqual(CourtCalibrator.inViewDivergencePx(offFrame, from: offFrame, sourceSize: sourceSize), .infinity)
    }

    func testOcclusionKeepsHeldLockThenFallsBackAfterSustainedLoss() async {
        // Foreground occlusion during a rest (detector finds nothing) is NOT a geometry shift.
        // The held lock must be kept and drawn while paused (.rechecking), burning only the occlusion
        // budget, and abandoned to manual only after sustained total loss.
        let fake = FakeCourtKeypointDetector(queue: [observation(using: trueH)])
        let calibrator = CourtCalibrator(
            detector: fake,
            configuration: .init(
                warmupFrames: 1,
                lockHoldFrames: 1,
                recheckInterval: 1.0,
                recheckFailureFramesBeforeFallback: 3,
                recheckWarmupFrames: 1
            )
        )

        let lockA = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let fitA = fit(of: lockA)
        XCTAssertNotNil(fitA)

        // Two under-budget occlusion frames keep the held fit drawable (paused, not torn down).
        for (index, time) in [1.5, 1.6].enumerated() {
            let state = await calibrator.ingest(frame(at: time), sourceSize: sourceSize)
            guard case .rechecking(let held) = state else {
                return XCTFail("occlusion frame \(index): expected .rechecking, got \(state)")
            }
            XCTAssertEqual(held.homography, fitA?.homography, "held fit stays drawable through occlusion")
        }

        // Third consecutive occlusion frame exhausts the budget: manual fallback.
        let final = await calibrator.ingest(frame(at: 1.7), sourceSize: sourceSize)
        guard case .fallbackRequired = final else {
            return XCTFail("expected .fallbackRequired after the occlusion budget, got \(final)")
        }
    }

    // MARK: - Convergence budget, outlier rejection, confidence gate

    func testInitialConvergenceToleratesFailuresBeforeFallback() async {
        // One implausible fit must not flip straight to fallback. Under the budget the state
        // stays .warmingUp; only sustained failure gives up to manual.
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: clusteredH)),
            configuration: .init(
                warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 100,
                initialFailureFramesBeforeFallback: 3
            )
        )

        // framesSeen 1 (== warmup) fits and fails: 1st failure -> still warming.
        let first = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        guard case .warmingUp = first else { return XCTFail("1st failure should stay warming, got \(first)") }
        let second = await calibrator.ingest(frame(at: 0.1), sourceSize: sourceSize)
        guard case .warmingUp = second else { return XCTFail("2nd failure should stay warming, got \(second)") }
        // 3rd failure exhausts the budget.
        let third = await calibrator.ingest(frame(at: 0.2), sourceSize: sourceSize)
        XCTAssertEqual(third, .fallbackRequired)
    }

    func testLowConfidenceKeypointsAreGatedOut() async {
        // The confidence floor is a calibration-quality gate. Keypoints at 0.4 (below the ~0.5
        // default) are ignored, so a full-but-low-confidence frame contributes no accepted landmarks.
        let fake = FakeCourtKeypointDetector(returning: observation(using: trueH, confidence: 0.4))
        let calibrator = CourtCalibrator(
            detector: fake,
            configuration: .init(warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 100)
        )
        _ = await calibrator.ingest(frame(at: 0.0), sourceSize: sourceSize)
        let snapshot = await calibrator.debugSnapshot()
        XCTAssertEqual(snapshot.acceptedKeypoints, 0, "sub-floor keypoints are not accumulated")

        // The same geometry at 0.6 confidence is accepted and locks.
        let confident = FakeCourtKeypointDetector(returning: observation(using: trueH, confidence: 0.6))
        let calibrator2 = CourtCalibrator(
            detector: confident,
            configuration: .init(warmupFrames: 1, lockHoldFrames: 1, recheckInterval: 100)
        )
        let locked = await calibrator2.ingest(frame(at: 0.0), sourceSize: sourceSize)
        XCTAssertEqual(quality(of: locked), .full)
    }

    func testTemporalOutlierBurstDoesNotCorruptLockedFit() async {
        // After a stable cluster forms, a burst of adjacent-court / off-court detections on one
        // landmark is vetoed by the temporal-outlier gate, so the lock stays clean and low-error.
        // 8 clean frames seed a stable t_point cluster, then a 12-frame outlier MAJORITY. A plain
        // median would flip to the outlier (12 > 8) and the solver would drop t_point; the temporal
        // veto rejects the whole burst so t_point stays a clean inlier.
        var queue: [CourtKeypointObservation?] = []
        for index in 0..<20 {
            let burst = index >= 8
            queue.append(observation(using: trueH, outlier: burst ? .tPoint : nil))
        }
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(queue: queue),
            configuration: .init(warmupFrames: 20, lockHoldFrames: 1, recheckInterval: 100)
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<20 {
            state = await calibrator.ingest(frame(at: Double(index) * 0.1), sourceSize: sourceSize)
        }
        XCTAssertEqual(quality(of: state), .full, "temporal veto keeps t_point clean")
        XCTAssertTrue(fit(of: state)?.inliers.contains(.tPoint) ?? false, "t_point survives as an inlier")
        XCTAssertLessThan(fit(of: state)?.reprojectionErrorPx ?? .greatestFiniteMagnitude, 3.0)
    }

    // MARK: - Line refinement

    /// Moves every fit `dx` px right when it accepts, so a refined lock is easy to tell apart.
    private struct ShiftingRefiner: CourtFitRefining {
        var accepts: Bool
        var dx: Double = 3

        func refine(_ homography: CourtHomography, in image: CourtLineImage) -> CourtLineRefinement {
            let shift = simd_double3x3(columns: (SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(dx, 0, 1)))
            return CourtLineRefinement(
                input: homography,
                homography: accepts ? CourtHomography(courtToPixel: shift * homography.courtToPixel) : homography,
                accepted: accepts,
                reason: accepts ? "ok" : "rejected"
            )
        }
    }

    /// Full-size frames (the refiner needs them) 0.4 s apart, so each one is copied.
    private let fullSizeBuffer = makeTestPixelBuffer(width: 1920, height: 1080)

    private func fullSizeFrame(_ index: Int) -> CameraFrame {
        CameraFrame(pixelBuffer: fullSizeBuffer, time: Double(index) * 0.4, orientation: .up)
    }

    private func assertPixel(
        of state: CourtCalibrationState,
        matches h: simd_double3x3,
        shiftedBy dx: Double,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let t = SIMD2(Double(SquashCourtGeometry.tPointM.x), Double(SquashCourtGeometry.tPointM.y))
        guard let locked = fit(of: state)?.homography.pixel(forCourtMeters: t) else {
            return XCTFail("expected a lock, got \(state)", file: file, line: line)
        }
        let expected = project(t, using: h)
        XCTAssertEqual(locked.x, expected.x + dx, accuracy: 0.01, file: file, line: line)
        XCTAssertEqual(locked.y, expected.y, accuracy: 0.01, file: file, line: line)
    }

    func testLockUsesTheRefinedFitWhenTheRefinerAcceptsIt() async {
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: trueH)),
            refiner: ShiftingRefiner(accepts: true),
            configuration: .init(warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 100)
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<5 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }

        assertPixel(of: state, matches: trueH, shiftedBy: 3)
        let accepted = await calibrator.debugSnapshot().lineRefinement?.accepted
        XCTAssertEqual(accepted, true)
    }

    func testLockKeepsTheNetworkFitWhenTheRefinerRejects() async {
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: trueH)),
            refiner: ShiftingRefiner(accepts: false),
            configuration: .init(warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 100)
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<5 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }

        assertPixel(of: state, matches: trueH, shiftedBy: 0)
        let accepted = await calibrator.debugSnapshot().lineRefinement?.accepted
        XCTAssertEqual(accepted, false)
    }

    func testLockKeepsTheNetworkFitWithFewerThanFiveFrameCopies() async {
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(returning: observation(using: trueH)),
            refiner: ShiftingRefiner(accepts: true),
            configuration: .init(warmupFrames: 4, lockHoldFrames: 1, recheckInterval: 100)
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<4 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }

        assertPixel(of: state, matches: trueH, shiftedBy: 0)
        let reason = await calibrator.debugSnapshot().lineRefinement?.reason
        XCTAssertEqual(reason, "4 frames")
    }

    func testRecheckSwapLocksOnTheRefinedNewFit() async {
        let calibrator = CourtCalibrator(
            detector: FakeCourtKeypointDetector(queue: Array(repeating: observation(using: trueH), count: 5)
                + Array(repeating: observation(using: shiftedH), count: 6)),
            refiner: ShiftingRefiner(accepts: true),
            configuration: .init(
                warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 1,
                recheckWarmupFrames: 5, recheckDivergenceFramesBeforeSwap: 2
            )
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<5 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }
        assertPixel(of: state, matches: trueH, shiftedBy: 3)

        // The re-check starts at 2.8 s, past the 1 s trust window; the sixth frame completes the swap.
        for index in 7..<13 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }
        assertPixel(of: state, matches: shiftedH, shiftedBy: 3)
    }

    /// Past the 40 px re-check tolerance over the floor in view.
    private let refinementBeyondTolerancePx = 60.0

    /// Feeds full-size frames `range` and returns each state, counting the re-checks that finished:
    /// once locked, the calibrator calls the detector only while it re-checks.
    private func feed(
        _ calibrator: CourtCalibrator,
        detector: FakeCourtKeypointDetector,
        frames range: Range<Int>
    ) async -> (states: [CourtCalibrationState], finishedRechecks: Int) {
        var states: [CourtCalibrationState] = []
        var finished = 0
        var calls = await detector.callCount
        var detectedLastFrame = false
        for index in range {
            states.append(await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize))
            let now = await detector.callCount
            if now == calls, detectedLastFrame { finished += 1 }
            detectedLastFrame = now > calls
            calls = now
        }
        return (states, finished)
    }

    func testStillCameraStaysLockedOnTheRefinedFitWhenRefinementMovedItPastTheRecheckTolerance() async {
        // The refiner moves the lock further than the re-check tolerance. A re-check's fresh fit
        // comes from the network, so it must be compared with the network fit the lock came from:
        // a still camera with small landmark jitter never pauses tracking or swaps.
        let jitter = makeNoise()
        let detector = FakeCourtKeypointDetector(queue: Array(repeating: observation(using: trueH), count: 5)
            + (0..<80).map { _ in observation(using: trueH, noise: jitter) })
        let calibrator = CourtCalibrator(
            detector: detector,
            refiner: ShiftingRefiner(accepts: true, dx: refinementBeyondTolerancePx),
            configuration: .init(warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 1, recheckWarmupFrames: 5)
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<5 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }
        assertPixel(of: state, matches: trueH, shiftedBy: refinementBeyondTolerancePx)
        guard case .locked(let refined) = state else { return XCTFail("expected a lock, got \(state)") }

        let run = await feed(calibrator, detector: detector, frames: 5..<60)
        XCTAssertGreaterThanOrEqual(run.finishedRechecks, 5)
        for (offset, state) in run.states.enumerated() {
            XCTAssertEqual(state, .locked(refined), "frame \(offset + 5) left the refined lock")
        }
    }

    func testRecheckAfterASwapComparesWithTheNewNetworkFit() async {
        // A genuine move swaps to the refined new fit after the sustained-divergence count. The
        // re-checks that follow on the moved, still camera keep that refined fit.
        let jitter = makeNoise()
        let swapAfter = 2
        let detector = FakeCourtKeypointDetector(queue: Array(repeating: observation(using: trueH), count: 5)
            + (0..<80).map { _ in observation(using: shiftedH, noise: jitter) })
        let calibrator = CourtCalibrator(
            detector: detector,
            refiner: ShiftingRefiner(accepts: true, dx: refinementBeyondTolerancePx),
            configuration: .init(
                warmupFrames: 5, lockHoldFrames: 1, recheckInterval: 1,
                recheckWarmupFrames: 5, recheckDivergenceFramesBeforeSwap: swapAfter
            )
        )
        var state: CourtCalibrationState = .idle
        for index in 0..<5 { state = await calibrator.ingest(fullSizeFrame(index), sourceSize: sourceSize) }
        guard case .locked(let first) = state else { return XCTFail("expected a lock, got \(state)") }

        // Two frames in the trust window, four of re-check warm-up, then the divergent frames.
        let moved = await feed(calibrator, detector: detector, frames: 5..<(11 + swapAfter))
        XCTAssertEqual(moved.states.dropLast(swapAfter).last, .locked(first))
        XCTAssertEqual(moved.states.dropLast().last, .rechecking(held: first))
        guard let swappedState = moved.states.last, case .locked(let swapped) = swappedState else {
            return XCTFail("expected a swap, got \(moved.states)")
        }
        XCTAssertEqual(swapped.homography.pixel(forCourtMeters: SIMD2(3.2, 5.44)).x,
                       project(SIMD2(3.2, 5.44), using: shiftedH).x + refinementBeyondTolerancePx,
                       accuracy: 2, "the swapped fit is refined")

        let after = await feed(calibrator, detector: detector, frames: (11 + swapAfter)..<70)
        XCTAssertGreaterThanOrEqual(after.finishedRechecks, 5)
        for (offset, state) in after.states.enumerated() {
            XCTAssertEqual(state, .locked(swapped), "frame \(offset + 11 + swapAfter) left the swapped lock")
        }
    }
}
