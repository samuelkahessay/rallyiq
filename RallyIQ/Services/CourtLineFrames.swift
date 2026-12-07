import Accelerate
import CoreVideo
import Foundation

/// Copies of a few recent camera frames, for the per-pixel median the line refiner reads. The only
/// place that reads camera pixels for the refiner.
///
/// Camera buffers come from AVCapture's small fixed pool, so they are copied, never retained. Each
/// copy is the full frame as 8-bit RGB (3 bytes per pixel; 6.2 MB at the court lens's 1920×1080),
/// because a half-resolution median doubled the refiner's worst floor error on the held-out clips.
/// The store keeps at most `capacity` copies spread over the time since it was last emptied: a
/// frame is copied only if `minimumSpacing` has passed since the last copy, and when the store is
/// full the copy whose neighbours are closest together is dropped, so the first and the newest
/// frames always stay. That spreads the median over the whole warm-up, so moving Players vanish.
struct CourtLineFrames: Sendable {
    static let capacity = 6
    static let minimumFrames = 5
    static let minimumSpacing: TimeInterval = 0.36

    private var frames: [(time: TimeInterval, pixels: [UInt8])] = []
    private var width = 0
    private var height = 0

    var count: Int { frames.count }

    mutating func removeAll() {
        frames = []
    }

    /// Copies `frame` if it is due. Frames that are not upright 32BGRA are ignored: the court lens
    /// delivers upright BGRA, and the homography lives in that upright pixel space.
    mutating func offer(_ frame: CameraFrame) {
        let buffer = frame.pixelBuffer
        guard frame.orientation == .up, CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA else {
            return
        }
        let frameWidth = CVPixelBufferGetWidth(buffer), frameHeight = CVPixelBufferGetHeight(buffer)
        if frameWidth != width || frameHeight != height || frame.time < (frames.last?.time ?? -.infinity) {
            frames = []
            width = frameWidth
            height = frameHeight
        }
        if let last = frames.last, frame.time - last.time < Self.minimumSpacing { return }
        guard let pixels = Self.rgb(of: buffer, width: frameWidth, height: frameHeight) else { return }
        frames.append((frame.time, pixels))
        if frames.count > Self.capacity {
            let interior = 1..<(frames.count - 1)
            let closest = interior.min { frames[$0 + 1].time - frames[$0 - 1].time < frames[$1 + 1].time - frames[$1 - 1].time }
            frames.remove(at: closest ?? 1)
        }
    }

    /// The per-pixel, per-channel median of the copies, or nil with fewer than `minimumFrames`.
    func median() -> CourtLineImage? {
        guard frames.count >= Self.minimumFrames else { return nil }
        let n = frames.count
        let byteCount = width * height * 3
        var out = [UInt8](repeating: 0, count: byteCount)
        let sources = frames.map(\.pixels)
        sources.withUnsafeBufferPointers { planes in
            out.withUnsafeMutableBufferPointer { output in
                withUnsafeTemporaryAllocation(of: UInt8.self, capacity: n) { values in
                    for i in 0..<byteCount {
                        for k in 0..<n {
                            let value = planes[k][i]
                            var j = k
                            while j > 0, values[j - 1] > value {
                                values[j] = values[j - 1]
                                j -= 1
                            }
                            values[j] = value
                        }
                        output[i] = n % 2 == 1
                            ? values[n / 2]
                            : UInt8((UInt16(values[n / 2 - 1]) + UInt16(values[n / 2]) + 1) / 2)
                    }
                }
            }
        }
        return CourtLineImage(width: width, height: height, pixels: out)
    }

    private static func rgb(of buffer: CVPixelBuffer, width: Int, height: Int) -> [UInt8]? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        let error = pixels.withUnsafeMutableBytes { destination -> vImage_Error in
            var source = vImage_Buffer(
                data: base,
                height: vImagePixelCount(height),
                width: vImagePixelCount(width),
                rowBytes: CVPixelBufferGetBytesPerRow(buffer)
            )
            var target = vImage_Buffer(
                data: destination.baseAddress,
                height: vImagePixelCount(height),
                width: vImagePixelCount(width),
                rowBytes: width * 3
            )
            return vImageConvert_BGRA8888toRGB888(&source, &target, vImage_Flags(kvImageNoFlags))
        }
        return error == kvImageNoError ? pixels : nil
    }
}

private extension Array where Element == [UInt8] {
    /// Calls `body` with a read-only pointer to each array's bytes.
    func withUnsafeBufferPointers<R>(_ body: ([UnsafeBufferPointer<UInt8>]) -> R) -> R {
        func nest(_ index: Int, _ collected: [UnsafeBufferPointer<UInt8>]) -> R {
            guard index < count else { return body(collected) }
            return self[index].withUnsafeBufferPointer { nest(index + 1, collected + [$0]) }
        }
        return nest(0, [])
    }
}
