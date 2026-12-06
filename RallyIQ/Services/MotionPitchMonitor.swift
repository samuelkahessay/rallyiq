import CoreMotion
import Foundation
import Observation

/// Publishes the camera mount pitch (angled up / level / angled down) by reading the device
/// gravity vector through CoreMotion. Uses `CMMotionManager` device-motion updates, which —
/// unlike `CMMotionActivityManager` — require no `NSMotionUsageDescription` entry.
@MainActor
@Observable
final class MotionPitchMonitor {
    private(set) var reading = CameraPitchReading(pitchDegrees: 0, mount: .level)

    /// Which lens the pitch is reported for. The view model updates this when the camera
    /// flips so the reading reflects the active optical axis (front inverts the rear pitch).
    var cameraFacing: CameraFacing = .back

    private let manager = CMMotionManager()

    func start() {
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 4.0
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let motion else { return }
            let x = motion.gravity.x
            let y = motion.gravity.y
            let z = motion.gravity.z
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.reading = CameraPitchClassifier.classify(
                    gravityX: x, gravityY: y, gravityZ: z,
                    facing: self.cameraFacing, previous: self.reading.mount
                )
            }
        }
    }

    func stop() {
        if manager.isDeviceMotionActive {
            manager.stopDeviceMotionUpdates()
        }
    }
}
