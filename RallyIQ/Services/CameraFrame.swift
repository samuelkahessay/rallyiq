import CoreVideo
import Foundation
import ImageIO

/// One camera frame handed from capture to analysis — the single frame currency shared
/// by every lens. Carries the pixel buffer plus its time on the recording timeline
/// (`presentationTime − firstVideoPresentationTime`) so detections align exactly with
/// the saved video for replay.
struct CameraFrame: @unchecked Sendable {
    let pixelBuffer: CVPixelBuffer
    let time: TimeInterval
    let orientation: CGImagePropertyOrientation
}
