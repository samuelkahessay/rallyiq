import AVFoundation
import XCTest
import UIKit
@testable import RallyIQ

final class CaptureGeometryTests: XCTestCase {
    func testLandscapeRightMapsToZero() {
        XCTAssertEqual(CaptureGeometry.rotationAngle(for: .landscapeRight), 0)
    }

    func testPortraitMapsToNinety() {
        XCTAssertEqual(CaptureGeometry.rotationAngle(for: .portrait), 90)
    }

    func testLandscapeLeftMapsToOneEighty() {
        XCTAssertEqual(CaptureGeometry.rotationAngle(for: .landscapeLeft), 180)
    }

    func testUpsideDownMapsToTwoSeventy() {
        XCTAssertEqual(CaptureGeometry.rotationAngle(for: .portraitUpsideDown), 270)
    }

    func testUnknownFallsBackToPortrait() {
        XCTAssertEqual(CaptureGeometry.rotationAngle(for: .unknown), 90)
    }

    func testDisplaySizeKeepsLandscapeForLandscapeAngles() {
        let sensor = CGSize(width: 1920, height: 1080)
        XCTAssertEqual(CaptureGeometry.displaySize(sensorSize: sensor, rotationAngle: 0), sensor)
        XCTAssertEqual(CaptureGeometry.displaySize(sensorSize: sensor, rotationAngle: 180), sensor)
    }

    func testDisplaySizeSwapsForPortraitAngles() {
        let sensor = CGSize(width: 1920, height: 1080)
        let portrait = CGSize(width: 1080, height: 1920)
        XCTAssertEqual(CaptureGeometry.displaySize(sensorSize: sensor, rotationAngle: 90), portrait)
        XCTAssertEqual(CaptureGeometry.displaySize(sensorSize: sensor, rotationAngle: 270), portrait)
    }

    func testRotationAngleDefaultsToBackCamera() {
        XCTAssertEqual(
            CaptureGeometry.rotationAngle(for: .portrait),
            CaptureGeometry.rotationAngle(for: .portrait, position: .back)
        )
    }

    func testFrontCameraMatchesBackAnglesByDefault() {
        let orientations: [UIInterfaceOrientation] = [.portrait, .landscapeLeft, .landscapeRight, .portraitUpsideDown]
        for orientation in orientations {
            XCTAssertEqual(
                CaptureGeometry.rotationAngle(for: orientation, position: .front),
                CaptureGeometry.rotationAngle(for: orientation, position: .back),
                "front angle should match back for \(orientation.rawValue) until tuned on device"
            )
        }
    }
}

final class CameraPitchClassifierTests: XCTestCase {
    /// Device-frame gravity z that yields the given rear-camera pitch (degrees above
    /// horizontal). The rear pitch is `asin(gravity.z)`, so the inverse is `sin(pitch)`.
    private func gravityZ(forPitch pitch: Double) -> Double {
        sin(pitch * .pi / 180)
    }

    func testLevelMountWhenCameraIsHorizontal() {
        let reading = CameraPitchClassifier.classify(
            gravityX: -1, gravityY: 0, gravityZ: 0, facing: .back, previous: nil)
        XCTAssertEqual(reading.mount, .level)
        XCTAssertEqual(reading.pitchDegrees, 0, accuracy: 0.001)
    }

    func testAngledUpWhenRearCameraPointsUp() {
        // gravity.z = +1 (phone screen-down) points the rear lens at the sky → angled up.
        let reading = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: 1, facing: .back, previous: nil)
        XCTAssertEqual(reading.mount, .angledUp)
        XCTAssertEqual(reading.pitchDegrees, 90, accuracy: 0.001)
    }

    func testAngledDownWhenRearCameraPointsDown() {
        // gravity.z = -1 (phone screen-up) points the rear lens at the ground → angled down.
        let reading = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: -1, facing: .back, previous: nil)
        XCTAssertEqual(reading.mount, .angledDown)
        XCTAssertEqual(reading.pitchDegrees, -90, accuracy: 0.001)
    }

    func testFrontCameraInvertsPitchSign() {
        // The front lens looks along +z, so the same gravity vector yields the opposite pitch.
        let back = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: 1, facing: .back, previous: nil)
        let front = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: 1, facing: .front, previous: nil)
        XCTAssertEqual(back.pitchDegrees, 90, accuracy: 0.001)
        XCTAssertEqual(back.mount, .angledUp)
        XCTAssertEqual(front.pitchDegrees, -90, accuracy: 0.001)
        XCTAssertEqual(front.mount, .angledDown)
    }

    func testModerateUpwardTiltClassifiesAsAngledUp() {
        let gz = gravityZ(forPitch: 20)
        let reading = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: gz, facing: .back, previous: nil)
        XCTAssertEqual(reading.mount, .angledUp)
    }

    func testHysteresisHoldsAngledUpInsideBuffer() {
        // 10° is inside the level band (12°) but within the hysteresis buffer (12−3=9°),
        // so a mount previously classified angledUp should not drop to level.
        let gz = gravityZ(forPitch: 10)
        let reading = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: gz, facing: .back, previous: .angledUp)
        XCTAssertEqual(reading.mount, .angledUp)
    }

    func testHysteresisReleasesAngledUpBelowBuffer() {
        let gz = gravityZ(forPitch: 8)
        let reading = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: gz, facing: .back, previous: .angledUp)
        XCTAssertEqual(reading.mount, .level)
    }

    func testLevelHoldsUntilPastUpperBuffer() {
        let inside = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: gravityZ(forPitch: 13), facing: .back, previous: .level)
        XCTAssertEqual(inside.mount, .level)

        let past = CameraPitchClassifier.classify(
            gravityX: 0, gravityY: 0, gravityZ: gravityZ(forPitch: 16), facing: .back, previous: .level)
        XCTAssertEqual(past.mount, .angledUp)
    }
}
