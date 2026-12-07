import CoreGraphics
import CoreVideo
import Foundation

/// Pixel-reading boundary for appearance signatures: samples a camera frame inside the shirt and
/// upper-leg regions of each body pose and hands the colours to the pure signature builder.
///
/// Cost per frame: one sparse grid over the background for the lighting reference plus a small grid
/// per region per Player, a few hundred pixel reads in all. A Player's clothing regions never reach
/// above the shoulder line, and the lighting reference skips every pose's whole bounding box, so no
/// face pixel feeds the signature.
enum PlayerAppearanceExtractor {
    static let frameGridColumns = 24
    static let frameGridRows = 14
    /// Margin added around a pose's joints when masking the Player out of the lighting reference.
    static let playerMaskMargin = 0.08
    static let regionGridSide = 10

    /// One signature per pose, in order. Nil for a pose whose regions are not on the frame, and
    /// for every pose when the buffer is not 32BGRA (the format the camera delivers).
    static func signatures(
        for poses: [CourtPlayerPose],
        in pixelBuffer: CVPixelBuffer
    ) -> [PlayerAppearanceSignature?] {
        guard !poses.isEmpty,
              CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA,
              CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else {
            return poses.map { _ in nil }
        }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let reader = BGRAReader(pixelBuffer) else {
            return poses.map { _ in nil }
        }

        let reference = FrameColorReference(samples: reader.samples(
            in: CGRect(x: 0, y: 0, width: 1, height: 1),
            columns: frameGridColumns,
            rows: frameGridRows,
            excluding: poses.compactMap(maskRect(for:))
        ))
        return poses.map { pose in
            let regions = PlayerAppearanceRegions(pose: pose)
            let torso = regions.torso.map { reader.samples(in: $0, columns: regionGridSide, rows: regionGridSide) } ?? []
            let legs = regions.legs.map { reader.samples(in: $0, columns: regionGridSide, rows: regionGridSide) } ?? []
            let signature = PlayerAppearanceSignature(torsoSamples: torso, legSamples: legs, reference: reference)
            return signature.hasEvidence ? signature : nil
        }
    }

    /// The Player's bounding box, padded, in normalised coordinates.
    private static func maskRect(for pose: CourtPlayerPose) -> CGRect? {
        let joints = pose.joints.values.filter { $0.confidence >= 0.15 }
        guard let minX = joints.map(\.x).min(), let maxX = joints.map(\.x).max(),
              let minY = joints.map(\.y).min(), let maxY = joints.map(\.y).max() else { return nil }
        return CGRect(
            x: minX - playerMaskMargin,
            y: minY - playerMaskMargin,
            width: maxX - minX + 2 * playerMaskMargin,
            height: maxY - minY + 2 * playerMaskMargin
        )
    }

    private struct BGRAReader {
        let base: UnsafePointer<UInt8>
        let width: Int
        let height: Int
        let bytesPerRow: Int

        init?(_ pixelBuffer: CVPixelBuffer) {
            guard let address = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            base = UnsafePointer(address.assumingMemoryBound(to: UInt8.self))
            width = CVPixelBufferGetWidth(pixelBuffer)
            height = CVPixelBufferGetHeight(pixelBuffer)
            bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        }

        /// Samples the centres of a `columns` x `rows` grid laid over `region` (normalised, origin
        /// top-left), fewer when the region is only a few pixels across. Grid points that fall inside
        /// any `excluded` rectangle are skipped.
        func samples(
            in region: CGRect,
            columns: Int,
            rows: Int,
            excluding excluded: [CGRect] = []
        ) -> [AppearanceColorSample] {
            guard width > 0, height > 0 else { return [] }
            let x0 = Int((region.minX * Double(width)).rounded(.down))
            let x1 = Int((region.maxX * Double(width)).rounded(.up))
            let y0 = Int((region.minY * Double(height)).rounded(.down))
            let y1 = Int((region.maxY * Double(height)).rounded(.up))
            let regionWidth = min(x1, width) - max(x0, 0)
            let regionHeight = min(y1, height) - max(y0, 0)
            guard regionWidth > 0, regionHeight > 0 else { return [] }

            let steps = (x: min(columns, regionWidth), y: min(rows, regionHeight))
            var result: [AppearanceColorSample] = []
            result.reserveCapacity(steps.x * steps.y)
            for row in 0..<steps.y {
                let y = max(y0, 0) + (2 * row + 1) * regionHeight / (2 * steps.y)
                for column in 0..<steps.x {
                    let x = max(x0, 0) + (2 * column + 1) * regionWidth / (2 * steps.x)
                    let normalized = CGPoint(x: (Double(x) + 0.5) / Double(width), y: (Double(y) + 0.5) / Double(height))
                    if excluded.contains(where: { $0.contains(normalized) }) { continue }
                    let pixel = base + y * bytesPerRow + x * 4
                    result.append(AppearanceColorSample(
                        red: Float(pixel[2]) / 255,
                        green: Float(pixel[1]) / 255,
                        blue: Float(pixel[0]) / 255
                    ))
                }
            }
            return result
        }
    }
}
