import AVFoundation
import SwiftUI

/// Slow-motion replay of one swing: plays the swing's time range from the full session
/// recording with the stored skeleton re-rendered on top, plus a range-clamped scrubber and
/// a metrics card. Reuses `SwingSkeletonOverlayView`, driven by the poses captured for the
/// swing rather than live inference.
struct SwingReplayView: View {
    let videoURL: URL
    let record: SwingRecord
    let handedness: PlayerHandedness
    let sourceSize: CGSize

    @Environment(\.dismiss) private var dismiss
    @State private var player = AVPlayer()
    @State private var currentTime: TimeInterval
    @State private var isPlaying = true

    private let ticker = Timer.publish(every: 1.0 / 30.0, on: .main, in: .common).autoconnect()

    init(videoURL: URL, record: SwingRecord, handedness: PlayerHandedness, sourceSize: CGSize) {
        self.videoURL = videoURL
        self.record = record
        self.handedness = handedness
        self.sourceSize = sourceSize
        _currentTime = State(initialValue: record.event.timeRange.lowerBound)
    }

    private var range: ClosedRange<TimeInterval> { record.event.timeRange }

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                ReplayPlayerLayer(player: player)
                SwingSkeletonOverlayView(
                    pose: poseAt(currentTime),
                    sourceSize: sourceSize,
                    handedness: handedness,
                    phase: phaseAt(currentTime)
                )
            }
            .background(Color.black)
            .aspectRatio(sourceSize.width / max(sourceSize.height, 1), contentMode: .fit)

            controls
        }
        .background(Color.black.ignoresSafeArea())
        .onAppear { configurePlayer() }
        .onDisappear { player.pause() }
        .onReceive(ticker) { _ in tick() }
    }

    private var controls: some View {
        VStack(spacing: 14) {
            HStack {
                Text(record.event.shotType.rawValue.capitalized)
                    .font(.headline)
                Spacer()
                Label("0.4× slow-mo", systemImage: "tortoise")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 16) {
                Button { togglePlay() } label: {
                    Image(systemName: isPlaying ? "pause.circle.fill" : "play.circle.fill")
                        .font(.system(size: 34))
                }
                Slider(
                    value: Binding(
                        get: { currentTime },
                        set: { seek(to: $0) }
                    ),
                    in: range
                )
            }

            metricsCard
        }
        .padding(18)
        .foregroundStyle(.white)
    }

    private var metricsCard: some View {
        let m = record.event.metrics
        return VStack(alignment: .leading, spacing: 8) {
            metricRow("Racquet prep height", String(format: "%.2f", m.prepHeight))
            metricRow("Prep earliness", String(format: "%.2fs", m.prepEarliness))
            metricRow("Elbow angle", "\(Int(m.elbowPrepAngle))°")
            metricRow("Swing smoothness", String(format: "%.0f%%", m.pathSmoothness * 100))
            metricRow("Follow-through", String(format: "%.2f", m.followThroughExtension))
            metricRow("Peak racquet speed", String(format: "%.1f", m.peakWristSpeed))
        }
        .font(.subheadline)
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func metricRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label).foregroundStyle(.secondary)
            Spacer()
            Text(value).fontWeight(.semibold).monospacedDigit()
        }
    }

    // MARK: - Playback

    private func configurePlayer() {
        player.replaceCurrentItem(with: AVPlayerItem(url: videoURL))
        seek(to: range.lowerBound)
        player.rate = 0.4
        isPlaying = true
    }

    private func tick() {
        let time = player.currentTime().seconds
        guard time.isFinite else { return }
        if time >= range.upperBound {
            seek(to: range.lowerBound)
            if isPlaying { player.rate = 0.4 }
        } else {
            currentTime = max(range.lowerBound, time)
        }
    }

    private func togglePlay() {
        isPlaying.toggle()
        player.rate = isPlaying ? 0.4 : 0
    }

    private func seek(to time: TimeInterval) {
        currentTime = min(range.upperBound, max(range.lowerBound, time))
        player.seek(to: CMTime(seconds: currentTime, preferredTimescale: 600),
                    toleranceBefore: .zero, toleranceAfter: .zero)
    }

    // MARK: - Pose lookup

    private func poseAt(_ time: TimeInterval) -> PoseFrame? {
        record.poses.min { abs($0.time - time) < abs($1.time - time) }
    }

    private func phaseAt(_ time: TimeInterval) -> SwingPhase {
        let times = record.event.phaseTimes
        let ordered: [SwingPhase] = [.prep, .downswing, .contact, .followThrough]
        var current: SwingPhase = .idle
        for phase in ordered {
            if let start = times[phase], time >= start { current = phase }
        }
        return current
    }
}

private struct ReplayPlayerLayer: UIViewRepresentable {
    let player: AVPlayer

    func makeUIView(context: Context) -> PlayerLayerView {
        let view = PlayerLayerView()
        view.playerLayer.player = player
        view.playerLayer.videoGravity = .resizeAspect
        return view
    }

    func updateUIView(_ uiView: PlayerLayerView, context: Context) {
        uiView.playerLayer.player = player
    }

    final class PlayerLayerView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
    }
}
