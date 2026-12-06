import Foundation

/// Which camera the pitch is being measured for. The rear lens looks along −z and the front
/// lens along +z, so their optical-axis pitches are opposite for the same gravity vector.
/// Declared here (rather than reusing `AVCaptureDevice.Position`) to keep this file free of
/// AVFoundation so the pitch math stays unit-testable.
enum CameraFacing: Sendable {
    case back
    case front
}

/// Classified camera pitch plus the underlying angle, derived purely from the device
/// gravity vector. No CoreMotion import here — the monitor supplies raw gravity so this
/// logic stays unit-testable.
struct CameraPitchReading: Sendable, Equatable {
    /// Camera optical-axis pitch above horizontal, in degrees. Positive = angled up.
    var pitchDegrees: Double
    var mount: CameraMountPitch
}

enum CameraPitchClassifier {
    /// Half-width of the "level" band, in degrees.
    static let levelBand = 12.0
    /// Extra degrees a reading must cross past a boundary before the class flips, to stop
    /// the on-screen chip flickering when the mount sits near a threshold.
    static let hysteresis = 3.0

    /// Camera optical-axis pitch above horizontal, from the device-frame gravity z-component.
    /// The rear camera looks along −z, so gravity.z ≈ +1 (phone screen-down) points the rear
    /// lens up, and gravity.z ≈ −1 (screen-up) points it down — hence `+asin(gravity.z)`. The
    /// front camera looks along +z, so its pitch is the negation. Independent of
    /// portrait/landscape roll.
    static func pitchDegrees(gravityZ: Double, facing: CameraFacing) -> Double {
        let rear = asin(max(-1, min(1, gravityZ))) * 180 / .pi
        return facing == .front ? -rear : rear
    }

    static func classify(
        gravityX: Double,
        gravityY: Double,
        gravityZ: Double,
        facing: CameraFacing,
        previous: CameraMountPitch?
    ) -> CameraPitchReading {
        let pitch = pitchDegrees(gravityZ: gravityZ, facing: facing)
        return CameraPitchReading(pitchDegrees: pitch, mount: mount(for: pitch, previous: previous))
    }

    private static func rawMount(for pitch: Double) -> CameraMountPitch {
        if pitch > levelBand { return .angledUp }
        if pitch < -levelBand { return .angledDown }
        return .level
    }

    private static func mount(for pitch: Double, previous: CameraMountPitch?) -> CameraMountPitch {
        guard let previous else { return rawMount(for: pitch) }
        switch previous {
        case .level:
            if pitch > levelBand + hysteresis { return .angledUp }
            if pitch < -(levelBand + hysteresis) { return .angledDown }
            return .level
        case .angledUp:
            return pitch < levelBand - hysteresis ? rawMount(for: pitch) : .angledUp
        case .angledDown:
            return pitch > -(levelBand - hysteresis) ? rawMount(for: pitch) : .angledDown
        }
    }
}
