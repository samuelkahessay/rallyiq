import SwiftUI

/// Post-session summary: headline stats, the coach's session paragraph, simple
/// first-half-vs-second-half trend strips, and the per-swing list. Tapping a swing opens its
/// slow-motion replay. Save commits the session to the library; Discard throws it away.
struct SwingStudioSummaryView: View {
    let swings: [SwingRecord]
    let videoURL: URL?
    let duration: TimeInterval?
    let mount: CameraMountPitch
    let handedness: PlayerHandedness
    let summaryText: String?
    let sourceSize: CGSize
    let onSave: () -> Void
    let onDiscard: () -> Void

    @State private var selectedSwing: SwingRecord?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    statHeader
                    if let videoURL {
                        ShareLink(item: videoURL, preview: SharePreview("Swing Studio session")) {
                            Label("Share session video", systemImage: "square.and.arrow.up")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 12)
                                .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    }
                    if let summaryText {
                        Text(summaryText)
                            .font(.callout)
                            .padding(14)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    }
                    trends
                    swingList
                }
                .padding(20)
            }
            .navigationTitle("Practice Summary")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Discard", role: .destructive, action: onDiscard)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save", action: onSave).disabled(videoURL == nil)
                }
            }
            .sheet(item: $selectedSwing) { record in
                if let videoURL {
                    SwingReplayView(videoURL: videoURL, record: record, handedness: handedness, sourceSize: sourceSize)
                }
            }
        }
    }

    private var statHeader: some View {
        HStack(spacing: 12) {
            stat("Swings", "\(swings.count)")
            stat("Duration", durationText)
            stat("Top speed", String(format: "%.1f", peakSpeed))
            stat("Mount", mount.displayName)
        }
    }

    private func stat(_ label: String, _ value: String) -> some View {
        VStack(spacing: 4) {
            Text(value).font(.title3.bold()).monospacedDigit()
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private var trends: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Trends (first half → second half)")
                .font(.headline)
            TrendStrip(label: "Prep earliness", values: split { $0.prepEarliness }, format: "%.2fs")
            TrendStrip(label: "Swing smoothness", values: split { $0.pathSmoothness }, format: "%.0f%%", scale: 100)
            TrendStrip(label: "Peak racquet speed", values: split { $0.peakWristSpeed }, format: "%.1f")
        }
    }

    private var swingList: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Swings").font(.headline)
            if swings.isEmpty {
                Text("No swings were detected this session.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            ForEach(swings) { record in
                Button { selectedSwing = record } label: {
                    HStack {
                        Image(systemName: "play.circle.fill").foregroundStyle(.green)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Swing \(record.event.index + 1) · \(record.event.shotType.rawValue.capitalized)")
                                .font(.subheadline.weight(.semibold))
                            Text("Prep \(String(format: "%.2fs", record.event.metrics.prepEarliness)) · "
                                 + "Speed \(String(format: "%.1f", record.event.metrics.peakWristSpeed))")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Image(systemName: "chevron.right").foregroundStyle(.tertiary)
                    }
                    .padding(12)
                    .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
    }

    // MARK: - Derived values

    private var durationText: String {
        guard let duration else { return "—" }
        return String(format: "%d:%02d", Int(duration) / 60, Int(duration) % 60)
    }

    private var peakSpeed: Double {
        swings.map(\.event.metrics.peakWristSpeed).max() ?? 0
    }

    /// Average of a metric over the first vs second half of the session.
    private func split(_ value: (SwingMetrics) -> Double) -> (Double, Double) {
        guard !swings.isEmpty else { return (0, 0) }
        let metrics = swings.map { value($0.event.metrics) }
        let mid = max(1, metrics.count / 2)
        let first = metrics.prefix(mid)
        let second = metrics.suffix(metrics.count - mid)
        let firstAvg = first.reduce(0, +) / Double(first.count)
        let secondAvg = second.isEmpty ? firstAvg : second.reduce(0, +) / Double(second.count)
        return (firstAvg, secondAvg)
    }
}

private struct TrendStrip: View {
    let label: String
    let values: (Double, Double)
    var format: String
    var scale: Double = 1

    var body: some View {
        let maxValue = max(values.0, values.1, 0.0001)
        VStack(alignment: .leading, spacing: 6) {
            Text(label).font(.subheadline)
            HStack(spacing: 10) {
                bar(values.0, max: maxValue, tint: .secondary)
                bar(values.1, max: maxValue, tint: .green)
            }
        }
    }

    private func bar(_ value: Double, max: Double, tint: Color) -> some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Capsule().fill(tint)
                    .frame(width: proxy.size.width * CGFloat(value / max))
            }
            .overlay(alignment: .trailing) {
                Text(String(format: format, value * scale))
                    .font(.caption2.weight(.semibold))
                    .monospacedDigit()
                    .padding(.trailing, 6)
            }
        }
        .frame(height: 22)
    }
}
