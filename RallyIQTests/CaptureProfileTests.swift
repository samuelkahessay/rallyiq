import XCTest
@testable import RallyIQ

final class CaptureProfileTests: XCTestCase {
    func testSwingProfileIsVideoOnlyRotatingSixtyFPS() {
        let profile = CaptureProfile.swing
        XCTAssertEqual(profile.targetFormat, .hd1080p60Preferred)
        XCTAssertEqual(profile.recording, .frameWriter)
        XCTAssertEqual(profile.orientation, .followInterface)
        XCTAssertTrue(profile.allowsCameraFlip)
        XCTAssertFalse(profile.needsMicrophone)
    }

    func testCourtProfileKeepsAudio() {
        let profile = CaptureProfile.court
        XCTAssertEqual(profile.targetFormat, .highPreset)
        XCTAssertEqual(profile.recording, .movieFile(audio: true))
        XCTAssertEqual(profile.orientation, .followInterface)
        XCTAssertFalse(profile.allowsCameraFlip)
        XCTAssertTrue(profile.needsMicrophone)
    }

    // MARK: - Lens policy

    func testCourtProfilePrefersUltraWideAndAllowsLensToggle() {
        // Match recording wants the widest court coverage and a way back to 1x.
        let profile = CaptureProfile.court
        XCTAssertTrue(profile.prefersUltraWide)
        XCTAssertTrue(profile.allowsLensToggle)
    }

    func testSwingProfileKeepsWideLensAndNoLensToggle() {
        // Swing analysis stays on the standard lens it was tuned for; no lens control.
        let profile = CaptureProfile.swing
        XCTAssertFalse(profile.prefersUltraWide)
        XCTAssertFalse(profile.allowsLensToggle)
    }

    // MARK: - LensSelection policy

    func testUltraWideChosenWhenRequestedAndAvailableEnablesCorrection() {
        let decision = LensSelection.resolve(
            desired: .ultraWide,
            ultraWideAvailable: true,
            distortionCorrectionSupported: true
        )
        XCTAssertEqual(decision.lens, .ultraWide)
        XCTAssertFalse(decision.didFallBackToWide)
        XCTAssertTrue(decision.enablesDistortionCorrection)
    }

    func testUltraWideFallsBackToWideWhenUnavailable() {
        let decision = LensSelection.resolve(
            desired: .ultraWide,
            ultraWideAvailable: false,
            distortionCorrectionSupported: true
        )
        XCTAssertEqual(decision.lens, .wide)
        XCTAssertTrue(decision.didFallBackToWide)
        // Correction is an ultra-wide concern only; the wide lens is left rectilinear as-is.
        XCTAssertFalse(decision.enablesDistortionCorrection)
    }

    func testUltraWideWithoutCorrectionSupportSkipsCorrection() {
        let decision = LensSelection.resolve(
            desired: .ultraWide,
            ultraWideAvailable: true,
            distortionCorrectionSupported: false
        )
        XCTAssertEqual(decision.lens, .ultraWide)
        XCTAssertFalse(decision.didFallBackToWide)
        XCTAssertFalse(decision.enablesDistortionCorrection)
    }

    func testWideRequestNeverFallsBackOrEnablesCorrection() {
        let decision = LensSelection.resolve(
            desired: .wide,
            ultraWideAvailable: true,
            distortionCorrectionSupported: true
        )
        XCTAssertEqual(decision.lens, .wide)
        XCTAssertFalse(decision.didFallBackToWide)
        XCTAssertFalse(decision.enablesDistortionCorrection)
    }

    func testIsPortraitFalseForLandscapeVideo() {
        XCTAssertFalse(CaptureGeometry.isPortrait(
            naturalSize: CGSize(width: 1920, height: 1080),
            preferredTransform: .identity
        ))
    }

    func testIsPortraitTrueForRotatedLandscapeBuffer() {
        // iPhone portrait recordings are landscape buffers with a 90° preferred transform.
        XCTAssertTrue(CaptureGeometry.isPortrait(
            naturalSize: CGSize(width: 1920, height: 1080),
            preferredTransform: CGAffineTransform(rotationAngle: .pi / 2)
        ))
    }

    func testIsPortraitTrueForNativePortraitDimensions() {
        XCTAssertTrue(CaptureGeometry.isPortrait(
            naturalSize: CGSize(width: 1080, height: 1920),
            preferredTransform: .identity
        ))
    }

    // Court Review derives its video aspect from the asset, not a hardcoded 16:9.
    func testDisplayAspectRatioIsLandscapeForLandscapeBuffer() {
        XCTAssertEqual(
            CaptureGeometry.displayAspectRatio(naturalSize: CGSize(width: 1920, height: 1080), preferredTransform: .identity),
            16.0 / 9.0, accuracy: 0.001
        )
    }

    func testDisplayAspectRatioIsPortraitForRotatedBuffer() {
        // Portrait recording = landscape buffer + 90° preferred transform → 9:16.
        XCTAssertEqual(
            CaptureGeometry.displayAspectRatio(naturalSize: CGSize(width: 1920, height: 1080), preferredTransform: CGAffineTransform(rotationAngle: .pi / 2)),
            9.0 / 16.0, accuracy: 0.001
        )
    }

    func testDisplayAspectRatioFallsBackToSixteenNineOnDegenerateSize() {
        XCTAssertEqual(
            CaptureGeometry.displayAspectRatio(naturalSize: .zero, preferredTransform: .identity),
            16.0 / 9.0, accuracy: 0.001
        )
    }

    func testModelAvailabilityMatchesWhatTheDetectorAccepts() {
        // The court model is optional in a build (scripts/fetch-court-model). Whether or not it is
        // bundled, the UI must offer automatic Court Lock exactly when the detector will run it.
        XCTAssertEqual(ModelAvailability.probe().courtKeypoints, VisionCourtKeypointDetector().isAvailable)
    }

    // ModelAvailability probes actual loadability, not mere file presence.
    func testModelAvailabilityReportsUnloadableModelsAsUnavailable() {
        // A bundle with no compiled models → nothing loadable → honest false (degrade to manual).
        let empty = Bundle(for: CaptureProfileTests.self)
        let availability = ModelAvailability.probe(bundle: empty)
        XCTAssertFalse(availability.courtKeypoints)
    }
}
