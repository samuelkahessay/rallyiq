import SwiftUI
import simd

struct CourtPlayersOverlayView: View {
    var snapshot: CourtTrackingSnapshot?
    var sourceSize: CGSize
    var videoRect: CGRect

    var body: some View {
        ZStack {
            Canvas { context, _ in
                guard let snapshot else { return }
                for player in snapshot.players {
                    drawTrail(for: player, snapshot: snapshot, in: context)
                    drawMarker(for: player, snapshot: snapshot, in: context)
                }
            }

            if let snapshot {
                ForEach(snapshot.players) { player in
                    chip(for: player)
                        .position(chipPosition(for: player, snapshot: snapshot))
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func drawTrail(
        for player: CourtTrackedPlayer,
        snapshot: CourtTrackingSnapshot,
        in context: GraphicsContext
    ) {
        guard player.trailM.count > 1 else { return }
        var path = Path()
        for (index, point) in player.trailM.enumerated() {
            let view = viewPoint(forCourtPoint: point, snapshot: snapshot)
            if index == 0 {
                path.move(to: view)
            } else {
                path.addLine(to: view)
            }
        }
        context.stroke(path, with: .color(tint(for: player).opacity(0.65)), lineWidth: 3)
    }

    private func drawMarker(
        for player: CourtTrackedPlayer,
        snapshot: CourtTrackingSnapshot,
        in context: GraphicsContext
    ) {
        let point = viewPoint(forCourtPoint: player.courtPositionM, snapshot: snapshot)
        let radius: CGFloat = player.isCoasting ? 8 : 10
        let rect = CGRect(x: point.x - radius, y: point.y - radius, width: radius * 2, height: radius * 2)
        context.fill(Path(ellipseIn: rect), with: .color(tint(for: player).opacity(player.isCoasting ? 0.55 : 0.95)))
        context.stroke(Path(ellipseIn: rect.insetBy(dx: -2, dy: -2)), with: .color(.white.opacity(0.9)), lineWidth: 2)
    }

    private func chip(for player: CourtTrackedPlayer) -> some View {
        Text("\(player.label) \(player.tDistanceM, specifier: "%.1f")m")
            .font(.caption2.weight(.bold))
            .foregroundStyle(RallyIQTheme.onAccent)
            .padding(.horizontal, 7)
            .padding(.vertical, 4)
            .background(tint(for: player).opacity(player.isCoasting ? 0.65 : 0.95), in: Capsule())
    }

    private func chipPosition(for player: CourtTrackedPlayer, snapshot: CourtTrackingSnapshot) -> CGPoint {
        let point = viewPoint(forCourtPoint: player.courtPositionM, snapshot: snapshot)
        return CGPoint(
            x: min(max(point.x + 34, videoRect.minX + 28), videoRect.maxX - 28),
            y: min(max(point.y - 22, videoRect.minY + 14), videoRect.maxY - 14)
        )
    }

    private func viewPoint(forCourtPoint point: SIMD2<Double>, snapshot: CourtTrackingSnapshot) -> CGPoint {
        let pixel = snapshot.homography.pixel(forCourtMeters: point)
        return LiveOverlayProjection.viewPoint(forPixelPoint: pixel, sourceSize: sourceSize, in: videoRect)
    }

    private func tint(for player: CourtTrackedPlayer) -> Color {
        player.slot == .player1 ? RallyIQTheme.courtGreen : RallyIQTheme.tinRed
    }
}
