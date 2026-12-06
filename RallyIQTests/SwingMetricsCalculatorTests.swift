import XCTest
@testable import RallyIQ

final class SwingMetricsCalculatorTests: XCTestCase {
    private func detectWindow(_ frames: [PoseFrame], handedness: PlayerHandedness = .right) -> SwingObservationWindow? {
        var detector = SwingDetector(handedness: handedness)
        var buffer = PoseHistoryBuffer()
        for frame in frames {
            buffer.append(frame)
            if case .swingCompleted(let window) = detector.ingest(frame, history: buffer) {
                return window
            }
        }
        return nil
    }

    func testForehandMetricsAreInPlausibleRanges() throws {
        let frames = SyntheticSwingFactory.swing(shot: .forehand, includeHand: true)
        let window = try XCTUnwrap(detectWindow(frames))
        let slice = frames.filter { window.timeRange.contains($0.time) }
        let metrics = SwingMetricsCalculator(handedness: .right).metrics(window: window, frames: slice)

        XCTAssertGreaterThan(metrics.prepHeight, 0.3, "racquet starts well above the hips")
        XCTAssertGreaterThan(metrics.prepEarliness, 0.2)
        XCTAssertGreaterThan(metrics.elbowPrepAngle, 0)
        XCTAssertLessThan(metrics.elbowPrepAngle, 180)
        XCTAssertGreaterThan(metrics.peakWristSpeed, 3.0)
        XCTAssertGreaterThan(metrics.pathSmoothness, 0)
        XCTAssertLessThanOrEqual(metrics.pathSmoothness, 1)
        XCTAssertNotNil(metrics.wristCockAngle)
        XCTAssertNotNil(metrics.contactPoint)
    }

    func testForehandContactIsOnRacquetSide() throws {
        let frames = SyntheticSwingFactory.swing(shot: .forehand)
        let window = try XCTUnwrap(detectWindow(frames))
        let slice = frames.filter { window.timeRange.contains($0.time) }
        let metrics = SwingMetricsCalculator(handedness: .right).metrics(window: window, frames: slice)
        let contact = try XCTUnwrap(metrics.contactPoint)
        XCTAssertGreaterThan(contact.lateralOffset, 0, "forehand contact is on the racquet side")
    }

    func testMetricsAreInvariantToCameraDistance() throws {
        let frames = SyntheticSwingFactory.swing(shot: .forehand)
        let window = try XCTUnwrap(detectWindow(frames))
        let slice = frames.filter { window.timeRange.contains($0.time) }
        let calculator = SwingMetricsCalculator(handedness: .right)
        let base = calculator.metrics(window: window, frames: slice)

        // Scaling every joint about the image center mimics the player being farther away;
        // torso-normalized metrics should barely move.
        let scaled = slice.map { scale($0, by: 0.6, about: PlanarVector(x: 0.5, y: 0.5)) }
        let scaledMetrics = calculator.metrics(window: window, frames: scaled)

        XCTAssertEqual(base.prepHeight, scaledMetrics.prepHeight, accuracy: 0.02)
        XCTAssertEqual(base.peakWristSpeed, scaledMetrics.peakWristSpeed, accuracy: 0.2)
        XCTAssertEqual(base.elbowPrepAngle, scaledMetrics.elbowPrepAngle, accuracy: 0.5)
    }

    func testHeuristicClassifierIdentifiesShotType() async throws {
        let forehand = SyntheticSwingFactory.swing(shot: .forehand)
        let foreWindow = try XCTUnwrap(detectWindow(forehand))
        let foreType = await HeuristicSwingClassifier(handedness: .right)
            .classify(window: foreWindow, frames: forehand)
        XCTAssertEqual(foreType, .forehand)

        let backhand = SyntheticSwingFactory.swing(shot: .backhand)
        let backWindow = try XCTUnwrap(detectWindow(backhand))
        let backType = await HeuristicSwingClassifier(handedness: .right)
            .classify(window: backWindow, frames: backhand)
        XCTAssertEqual(backType, .backhand)
    }

    // MARK: - Helpers

    private func scale(_ frame: PoseFrame, by factor: Double, about center: PlanarVector) -> PoseFrame {
        func transform(_ p: PlanarVector) -> PlanarVector {
            center + (p - center) * factor
        }
        let joints = frame.joints.mapValues { joint -> JointPoint in
            let p = transform(joint.location)
            return JointPoint(x: p.x, y: p.y, confidence: joint.confidence)
        }
        return PoseFrame(time: frame.time, joints: joints, hand: frame.hand)
    }
}

// MARK: - Racquet overlay geometry

final class SwingRacquetGeometryTests: XCTestCase {
    private func jp(_ p: PlanarVector, _ c: Double = 0.9) -> JointPoint {
        JointPoint(x: p.x, y: p.y, confidence: c)
    }

    /// Builds a hand whose long axis (wrist → knuckle-row midpoint) points along `axis`,
    /// with the index/little knuckles spread perpendicular to it (non-collinear, unlike the
    /// degenerate synthetic factory hand) so the midpoint basis is genuinely exercised.
    private func hand(wrist: PlanarVector, axis: PlanarVector, span: Double = 0.04, confidence: Double = 0.9) -> HandPoseSnapshot {
        let a = axis.normalized()
        let perp = PlanarVector(x: -a.y, y: a.x)
        let mid = wrist + a * 0.05
        return HandPoseSnapshot(
            wrist: jp(wrist, confidence),
            indexMCP: jp(mid + perp * (span / 2), confidence),
            middleMCP: jp(mid, confidence),
            littleMCP: jp(mid - perp * (span / 2), confidence)
        )
    }

    private func angleBetween(_ u: PlanarVector, _ v: PlanarVector) -> Double {
        let cosine = max(-1, min(1, u.normalized().dot(v.normalized())))
        return acos(cosine) * 180 / .pi
    }

    func testShaftFollowsCockedHandAxisNotForearm() {
        let wrist = PlanarVector(x: 0.50, y: 0.50)
        let elbow = PlanarVector(x: 0.40, y: 0.50)            // forearm points right (+x)
        let forearm = (wrist - elbow).normalized()
        // Wrist cocked so the racquet points straight up (top-left space: up is -y).
        let h = hand(wrist: wrist, axis: PlanarVector(x: 0, y: -1))
        let result = SwingRacquetGeometry.shaftDirection(hand: h, wrist: wrist, elbow: elbow)

        XCTAssertLessThan(result.direction.y, -0.6, "shaft should point up, following the cocked hand")
        XCTAssertGreaterThan(angleBetween(result.direction, forearm), 60, "shaft must not collapse onto the forearm")
        XCTAssertGreaterThan(result.confidence, 0.5)
    }

    func testShaftNotFlippedWhenBeyond90FromForearm() {
        // Regression guard: the removed hard "negate if shaft·forearm < 0" rule would have
        // flipped a legitimately back-pointing (cocked/backhand) shaft toward the forearm.
        let wrist = PlanarVector(x: 0.50, y: 0.50)
        let elbow = PlanarVector(x: 0.40, y: 0.50)            // forearm points right (+x)
        let h = hand(wrist: wrist, axis: PlanarVector(x: -1, y: -1))  // up-left, ~135° from forearm
        let result = SwingRacquetGeometry.shaftDirection(hand: h, wrist: wrist, elbow: elbow)

        XCTAssertLessThan(result.direction.x, 0, "shaft must stay on the hand side, not flip toward the forearm")
        XCTAssertLessThan(result.direction.y, 0, "shaft should still point up")
    }

    func testFallsBackToForearmWhenHandMissing() {
        let wrist = PlanarVector(x: 0.50, y: 0.50)
        let elbow = PlanarVector(x: 0.40, y: 0.55)
        let forearm = (wrist - elbow).normalized()
        let result = SwingRacquetGeometry.shaftDirection(hand: nil, wrist: wrist, elbow: elbow)

        XCTAssertEqual(result.direction.x, forearm.x, accuracy: 1e-9)
        XCTAssertEqual(result.direction.y, forearm.y, accuracy: 1e-9)
        XCTAssertEqual(result.confidence, 0, accuracy: 1e-9)
    }

    func testDegenerateKnuckleSpanStaysFinite() {
        let wrist = PlanarVector(x: 0.50, y: 0.50)
        let elbow = PlanarVector(x: 0.40, y: 0.50)
        // All knuckles collapsed onto the wrist: no usable hand axis.
        let collapsed = HandPoseSnapshot(wrist: jp(wrist), indexMCP: jp(wrist), middleMCP: jp(wrist), littleMCP: jp(wrist))
        let result = SwingRacquetGeometry.shaftDirection(hand: collapsed, wrist: wrist, elbow: elbow)

        XCTAssertTrue(result.direction.x.isFinite && result.direction.y.isFinite)
        XCTAssertEqual(result.direction.length, 1, accuracy: 1e-6, "fallback direction is a unit vector")
        XCTAssertEqual(result.confidence, 0, accuracy: 1e-9, "no knuckle span → no confidence")
    }

    func testHandednessSymmetry() {
        let elbowR = PlanarVector(x: 0.40, y: 0.50)
        let wrist = PlanarVector(x: 0.50, y: 0.50)
        let axisR = PlanarVector(x: 0.3, y: -1)
        let right = SwingRacquetGeometry.shaftDirection(hand: hand(wrist: wrist, axis: axisR), wrist: wrist, elbow: elbowR)
        // Mirror everything across x = 0.5.
        func mx(_ p: PlanarVector) -> PlanarVector { PlanarVector(x: 1 - p.x, y: p.y) }
        let elbowL = mx(elbowR)
        let axisL = PlanarVector(x: -axisR.x, y: axisR.y)
        let left = SwingRacquetGeometry.shaftDirection(hand: hand(wrist: mx(wrist), axis: axisL), wrist: mx(wrist), elbow: elbowL)

        XCTAssertEqual(right.direction.x, -left.direction.x, accuracy: 1e-6)
        XCTAssertEqual(right.direction.y, left.direction.y, accuracy: 1e-6)
    }
}

final class RacquetDirectionSmootherTests: XCTestCase {
    func testReturnsFirstSampleImmediately() {
        var s = RacquetDirectionSmoother()
        let out = s.update(direction: PlanarVector(x: 1, y: 0), confidence: 1, time: 0)
        let d = try! XCTUnwrap(out)
        XCTAssertEqual(d.x, 1, accuracy: 1e-6)
        XCTAssertEqual(d.y, 0, accuracy: 1e-6)
    }

    func testEasesTowardNewDirectionGradually() {
        var s = RacquetDirectionSmoother()
        _ = s.update(direction: PlanarVector(x: 1, y: 0), confidence: 1, time: 0)            // angle 0
        let target = PlanarVector(x: cos(0.4), y: sin(0.4))                                   // 0.4 rad < jump bypass
        let out = try! XCTUnwrap(s.update(direction: target, confidence: 1, time: 0.02))
        let angle = atan2(out.y, out.x)
        XCTAssertGreaterThan(angle, 0.0, "should move toward the new angle")
        XCTAssertLessThan(angle, 0.4, "but not snap all the way (EMA)")
    }

    func testNeverCancelsToZeroAcrossOppositeDirections() {
        var s = RacquetDirectionSmoother()
        let dirs = [0.0, 3.0, 0.2, 2.9, 0.1].map { PlanarVector(x: cos($0), y: sin($0)) }  // near-opposite alternation
        for (i, d) in dirs.enumerated() {
            let out = try! XCTUnwrap(s.update(direction: d, confidence: 1, time: Double(i) * 0.02))
            XCTAssertEqual(out.length, 1, accuracy: 1e-6, "smoothed direction is always a unit vector")
        }
    }

    func testHoldsLastGoodWithinWindowThenExpires() {
        var s = RacquetDirectionSmoother()
        _ = s.update(direction: PlanarVector(x: 1, y: 0), confidence: 1, time: 0)
        let held = try! XCTUnwrap(s.update(direction: nil, confidence: 0, time: 0.1))      // within 0.25s
        XCTAssertEqual(held.x, 1, accuracy: 1e-6)
        XCTAssertNil(s.update(direction: nil, confidence: 0, time: 0.5), "expires past the hold window")
    }

    func testResetClearsState() {
        var s = RacquetDirectionSmoother()
        _ = s.update(direction: PlanarVector(x: 1, y: 0), confidence: 1, time: 0)
        s.reset()
        XCTAssertNil(s.update(direction: nil, confidence: 0, time: 0.01), "no held direction after reset")
    }
}
