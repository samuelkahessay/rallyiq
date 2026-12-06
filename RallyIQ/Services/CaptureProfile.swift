import Foundation

/// Per-lens capture configuration: what the camera should optimize for and how a
/// session is recorded. Lenses differ here so `LiveCamera` doesn't re-derive policy.
struct CaptureProfile: Sendable, Equatable {
    enum Recording: Sendable, Equatable {
        /// Per-frame H.264 writer, video-only — frame times align poses with the video.
        case frameWriter
        /// AVCaptureMovieFileOutput; audio: true keeps the soundtrack.
        case movieFile(audio: Bool)
    }

    enum OrientationPolicy: Sendable, Equatable {
        case followInterface
    }

    enum TargetFormat: Sendable, Equatable {
        /// 1080p60 when the device offers it (smooth swing motion), else `.high`.
        case hd1080p60Preferred
        case highPreset
    }

    var targetFormat: TargetFormat
    var recording: Recording
    var orientation: OrientationPolicy
    var allowsCameraFlip: Bool
    /// The back lens the session starts on. Court capture opens on the 0.5x ultra-wide to fit
    /// more of the court + landmarks; swing stays on the standard lens it was tuned for.
    var prefersUltraWide: Bool
    /// Whether the UI may switch between the 0.5x and 1x back lenses mid-setup (frozen once
    /// recording starts). Only the court flow exposes this control.
    var allowsLensToggle: Bool

    var needsMicrophone: Bool {
        if case .movieFile(audio: true) = recording { return true }
        return false
    }

    static let swing = CaptureProfile(
        targetFormat: .hd1080p60Preferred,
        recording: .frameWriter,
        orientation: .followInterface,
        allowsCameraFlip: true,
        prefersUltraWide: false,
        allowsLensToggle: false
    )

    static let court = CaptureProfile(
        targetFormat: .highPreset,
        recording: .movieFile(audio: true),
        orientation: .followInterface,
        allowsCameraFlip: false,
        prefersUltraWide: true,
        allowsLensToggle: true
    )
}

/// Unified camera lifecycle status (replaces SwingStudioCameraStatus and
/// LiveCourtCameraStatus, which had drifted into near-identical twins).
enum CameraStatus: Equatable, Sendable {
    case idle
    case requestingAccess
    case ready
    case denied
    case unavailable
    case failed(String)
}
