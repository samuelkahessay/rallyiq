import SwiftUI
import simd

/// Draws the projected squash court — lines, service boxes, the T and its control zone — over the
/// live camera preview, given a fitted `CourtCalibrationFit`. Mirrors `SwingSkeletonOverlayView`'s
/// `Canvas` + `LiveOverlayProjection` approach so it lines up with the preview's `.resizeAspect`.
///
/// Projection per point: court-meters → `CourtHomography.pixel` → pixel `CourtPoint` →
/// `LiveOverlayProjection.viewPoint` → screen. Line color/style encode calibration quality
/// (green solid = full, yellow dashed = degraded); nothing draws without a calibration.
struct CourtOverlayView: View {
    var calibration: CourtCalibrationFit?
    var sourceSize: CGSize
    /// Flip horizontally to track a mirrored (front-camera) preview; the homography stays truthful.
    var mirrored: Bool = false

    var body: some View {
        Canvas { context, size in
            guard let calibration else { return }
            let homography = calibration.homography
            let videoRect = LiveOverlayProjection.fittedRect(for: sourceSize, in: size)

            func project(_ courtMeters: SIMD2<Float>) -> CGPoint {
                var pixel = homography.pixel(forCourtMeters: SIMD2(Double(courtMeters.x), Double(courtMeters.y)))
                if mirrored { pixel = CourtPoint(x: Double(sourceSize.width) - pixel.x, y: pixel.y) }
                return LiveOverlayProjection.viewPoint(forPixelPoint: pixel, sourceSize: sourceSize, in: videoRect)
            }

            let degraded = calibration.quality == .degraded
            let lineColor: Color = calibration.quality == .full ? .green : .yellow
            let lineStyle = StrokeStyle(lineWidth: 2.5, lineCap: .round, lineJoin: .round,
                                        dash: degraded ? [6, 5] : [])

            for line in SquashCourtGeometry.courtLines {
                var path = Path()
                path.move(to: project(line.start))
                path.addLine(to: project(line.end))
                context.stroke(path, with: .color(lineColor.opacity(0.85)), style: lineStyle)
            }

            // T-control zone: a circle of CONTROL_RADIUS_M around the T, sampled in court space so
            // perspective turns it into the correct ellipse on screen.
            context.stroke(courtCircle(center: SquashCourtGeometry.tPointM, radiusM: 1.5, project: project),
                           with: .color(.cyan.opacity(0.6)), lineWidth: 2)

            drawCross(at: project(SquashCourtGeometry.tPointM), in: context)
        }
        .allowsHitTesting(false)
    }

    private func courtCircle(center: SIMD2<Float>, radiusM: Float,
                             project: (SIMD2<Float>) -> CGPoint) -> Path {
        var path = Path()
        let steps = 48
        for i in 0...steps {
            let angle = Float(i) / Float(steps) * 2 * .pi
            let point = SIMD2(center.x + radiusM * cos(angle), center.y + radiusM * sin(angle))
            let view = project(point)
            if i == 0 { path.move(to: view) } else { path.addLine(to: view) }
        }
        return path
    }

    private func drawCross(at point: CGPoint, in context: GraphicsContext) {
        let radius: CGFloat = 9
        var path = Path()
        path.move(to: CGPoint(x: point.x - radius, y: point.y))
        path.addLine(to: CGPoint(x: point.x + radius, y: point.y))
        path.move(to: CGPoint(x: point.x, y: point.y - radius))
        path.addLine(to: CGPoint(x: point.x, y: point.y + radius))
        context.stroke(path, with: .color(.cyan), lineWidth: 3)
    }
}
