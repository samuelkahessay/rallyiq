import SwiftUI

/// Draws the live skeleton, inferred racquet line, and a fading wrist trail over the camera
/// preview. Uses a SwiftUI `Canvas` (the ~18 segments + joints + trail redraw in well under
/// a millisecond) driven by the latest `PoseFrame`. Coordinate mapping reuses
/// `LiveOverlayProjection`, so it lines up with the preview's `.resizeAspect` gravity.
struct SwingSkeletonOverlayView: View {
    var pose: PoseFrame?
    var trail: [PlanarVector] = []
    var sourceSize: CGSize
    var handedness: PlayerHandedness
    var phase: SwingPhase = .idle
    /// When a coaching cue is active, the joint its arrow points at — highlighted with a bright
    /// ring so the player sees *where* to fix, alongside the big cue symbol in the HUD.
    var focusJoint: SwingBodyJoint?
    /// Ring colour for `focusJoint` — yellow to correct, green to reinforce good form.
    var focusJointColor: Color = .yellow
    /// Mirror the skeleton horizontally to track a mirrored (front-camera) preview. The pose
    /// data itself stays un-mirrored — only the display is flipped — so handedness and the
    /// saved replay (which renders un-mirrored) remain correct.
    var mirrored: Bool = false

    private static let bones: [(SwingBodyJoint, SwingBodyJoint)] = [
        (.nose, .neck),
        (.neck, .leftShoulder), (.neck, .rightShoulder),
        (.leftShoulder, .leftElbow), (.leftElbow, .leftWrist),
        (.rightShoulder, .rightElbow), (.rightElbow, .rightWrist),
        (.neck, .root),
        (.root, .leftHip), (.root, .rightHip),
        (.leftHip, .leftKnee), (.leftKnee, .leftAnkle),
        (.rightHip, .rightKnee), (.rightKnee, .rightAnkle)
    ]

    var body: some View {
        Canvas { context, size in
            guard let pose else { return }
            let videoRect = LiveOverlayProjection.fittedRect(for: sourceSize, in: size)

            func project(_ point: PlanarVector) -> CGPoint {
                let x = mirrored ? (1 - point.x) : point.x
                return LiveOverlayProjection.viewPoint(
                    forPixelPoint: CourtPoint(
                        x: x * Double(sourceSize.width),
                        y: point.y * Double(sourceSize.height)
                    ),
                    sourceSize: sourceSize,
                    in: videoRect
                )
            }

            drawTrail(in: context, project: project)
            drawBones(pose, in: context, project: project)
            drawJoints(pose, in: context, project: project)
            drawFocusRing(pose, in: context, project: project)
        }
        .allowsHitTesting(false)
    }

    private func drawFocusRing(_ pose: PoseFrame, in context: GraphicsContext, project: (PlanarVector) -> CGPoint) {
        guard let focusJoint, let point = pose.point(focusJoint) else { return }
        let center = project(point)
        let radius: CGFloat = 16
        context.stroke(
            Path(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)),
            with: .color(focusJointColor),
            style: StrokeStyle(lineWidth: 3)
        )
    }

    private func drawTrail(in context: GraphicsContext, project: (PlanarVector) -> CGPoint) {
        guard trail.count > 1 else { return }
        var path = Path()
        path.move(to: project(trail[0]))
        for point in trail.dropFirst() { path.addLine(to: project(point)) }
        context.stroke(
            path,
            with: .color(accent.opacity(0.55)),
            style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round)
        )
    }

    private func drawBones(_ pose: PoseFrame, in context: GraphicsContext, project: (PlanarVector) -> CGPoint) {
        for (a, b) in Self.bones {
            guard let pa = pose.point(a), let pb = pose.point(b) else { continue }
            var path = Path()
            path.move(to: project(pa))
            path.addLine(to: project(pb))
            context.stroke(
                path,
                with: .color(.white.opacity(0.9)),
                style: StrokeStyle(lineWidth: 4, lineCap: .round)
            )
        }
    }

    private func drawJoints(_ pose: PoseFrame, in context: GraphicsContext, project: (PlanarVector) -> CGPoint) {
        for joint in SwingBodyJoint.allCases {
            guard let point = pose.point(joint) else { continue }
            let center = project(point)
            let radius: CGFloat = 3.5
            context.fill(
                Path(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)),
                with: .color(accent)
            )
        }
    }

    private var accent: Color { phase.overlayColor }
}

extension SwingPhase {
    /// Colour signalling this phase on the live overlay — shared by the skeleton joints and the
    /// HUD phase tracker so the two never drift apart.
    var overlayColor: Color {
        switch self {
        case .idle: return .cyan
        case .prep: return .blue
        case .downswing: return .orange
        case .contact: return .red
        case .followThrough: return .green
        }
    }
}
