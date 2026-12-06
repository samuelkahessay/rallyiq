import CoreGraphics
import Foundation

/// The one coordinate seam between camera pixels and screen points. Both lenses map
/// through this: normalized/pixel space (top-left origin) → `.resizeAspect` fitted rect
/// → view space, and back (taps → pixels). Do not introduce a second convention.
enum LiveOverlayProjection {
    static func fittedRect(for sourceSize: CGSize, in containerSize: CGSize) -> CGRect {
        let sourceAspect = sourceSize.width / max(sourceSize.height, 1)
        let containerAspect = containerSize.width / max(containerSize.height, 1)
        let fittedSize: CGSize

        if containerAspect > sourceAspect {
            fittedSize = CGSize(width: containerSize.height * sourceAspect, height: containerSize.height)
        } else {
            fittedSize = CGSize(width: containerSize.width, height: containerSize.width / sourceAspect)
        }

        return CGRect(
            x: (containerSize.width - fittedSize.width) / 2,
            y: (containerSize.height - fittedSize.height) / 2,
            width: fittedSize.width,
            height: fittedSize.height
        )
    }

    static func pixelRect(fromVisionBoundingBox boundingBox: CGRect, sourceSize: CGSize) -> CGRect {
        CGRect(
            x: boundingBox.minX * sourceSize.width,
            y: (1 - boundingBox.maxY) * sourceSize.height,
            width: boundingBox.width * sourceSize.width,
            height: boundingBox.height * sourceSize.height
        )
    }

    static func viewRect(forPixelRect pixelRect: CGRect, sourceSize: CGSize, in videoRect: CGRect) -> CGRect {
        CGRect(
            x: videoRect.minX + (pixelRect.minX / sourceSize.width) * videoRect.width,
            y: videoRect.minY + (pixelRect.minY / sourceSize.height) * videoRect.height,
            width: (pixelRect.width / sourceSize.width) * videoRect.width,
            height: (pixelRect.height / sourceSize.height) * videoRect.height
        )
    }

    static func viewPoint(forPixelPoint point: CourtPoint, sourceSize: CGSize, in videoRect: CGRect) -> CGPoint {
        CGPoint(
            x: videoRect.minX + CGFloat(point.x / Double(sourceSize.width)) * videoRect.width,
            y: videoRect.minY + CGFloat(point.y / Double(sourceSize.height)) * videoRect.height
        )
    }

    static func pixelPoint(forViewPoint point: CGPoint, sourceSize: CGSize, in videoRect: CGRect) -> CourtPoint {
        CourtPoint(
            x: Double((point.x - videoRect.minX) / videoRect.width) * Double(sourceSize.width),
            y: Double((point.y - videoRect.minY) / videoRect.height) * Double(sourceSize.height)
        )
    }
}
