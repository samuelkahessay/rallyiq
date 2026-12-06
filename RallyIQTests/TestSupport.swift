import XCTest
import Foundation
import CoreVideo
@testable import RallyIQ

// MARK: - Test bundle anchoring

/// Anchors the test bundle so shared helpers can resolve bundled resources without a
/// reference to a specific `XCTestCase` subclass.
final class TestBundleMarker {}

/// The bundle that contains the test target's resources.
let testBundle = Bundle(for: TestBundleMarker.self)

// MARK: - Temporary directories

/// Creates a unique temporary directory under the system temp dir and returns its URL.
/// Each call yields a fresh `UUID`-named subdirectory so tests stay isolated.
func makeTemporaryDirectory() -> URL {
    let url = FileManager.default.temporaryDirectory
        .appending(path: "RallyIQTests")
        .appending(path: UUID().uuidString)
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

// MARK: - Calibration draft factory

/// Builds a fully populated `CalibrationDraft` (both players placed, eight landmarks set)
/// suitable for exercising "calibrated" session flows.
func makeCompleteCalibrationDraft() -> CalibrationDraft {
    var draft = CalibrationDraft(calibrationFrameNumber: 300, calibrationTimestampMs: 10_000)
    draft.player1InitialPx = CourtPoint(x: 420, y: 710)
    draft.player2InitialPx = CourtPoint(x: 760, y: 700)
    for (index, landmark) in CalibrationLandmark.allCases.prefix(8).enumerated() {
        draft.setPoint(CourtPoint(x: Double(index), y: Double(index + 1)), for: landmark)
    }
    return draft
}

// MARK: - String helpers

extension String {
    var nilIfBlank: String? {
        let trimmed = trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    var hexColorComponents: (red: Double, green: Double, blue: Double)? {
        let value = trimmingCharacters(in: .whitespacesAndNewlines)
        guard value.hasPrefix("#"), value.count == 7 else {
            return nil
        }
        let digits = String(value.dropFirst())
        guard let number = Int(digits, radix: 16) else {
            return nil
        }
        return (
            red: Double((number >> 16) & 0xFF) / 255.0,
            green: Double((number >> 8) & 0xFF) / 255.0,
            blue: Double(number & 0xFF) / 255.0
        )
    }
}

// MARK: - Court keypoint detector fake

/// A fake `CourtKeypointDetecting` for `CourtCalibrator` tests: serves either a constant
/// observation or a queue of them, and counts how many times `detect` was called so tests can
/// assert that per-frame detection halts once the calibrator locks. Mirrors the
/// graceful-nil case: a `nil` observation models the absent model.
actor FakeCourtKeypointDetector: CourtKeypointDetecting {
    private(set) var callCount = 0
    private var queue: [CourtKeypointObservation?]
    private let constant: CourtKeypointObservation?

    /// Always returns `observation` (pass nil to model the absent model).
    init(returning observation: CourtKeypointObservation?) {
        self.queue = []
        self.constant = observation
    }

    /// Serves `observations` in order, then returns nil once exhausted.
    init(queue observations: [CourtKeypointObservation?]) {
        self.queue = observations
        self.constant = nil
    }

    func detect(in frame: CameraFrame) async throws -> CourtKeypointObservation? {
        callCount += 1
        if !queue.isEmpty { return queue.removeFirst() }
        return constant
    }
}

/// A small BGRA pixel buffer for constructing `CameraFrame`s in tests where the pixels are
/// irrelevant (the fake detector ignores frame content).
func makeTestPixelBuffer(width: Int = 2, height: Int = 2) -> CVPixelBuffer {
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, nil, &buffer)
    return buffer!
}
