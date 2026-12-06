import AVKit
import SwiftUI

/// Read-only on-device court review: per-player mobility tiles + a seekable clip whose
/// coaching-cue timeline seeks the video when a cue is tapped. An instant, offline record of
/// the live court coach for the take.
struct CourtReviewView: View {
    let report: CourtReviewReport
    let videoURL: URL
    let resolver: ConceptResolver

    @State private var player: AVPlayer
    @State private var prioritySelection: PrioritySelection?
    /// Player aspect ratio, resolved from the recorded track (portrait takes are not 16:9).
    /// Seeded to 16:9 so the frame doesn't jump once the asset loads for landscape footage.
    @State private var videoAspect: CGFloat = 16.0 / 9.0

    private struct PrioritySelection: Identifiable {
        var id: String { resolved.concept.id }
        let resolved: ResolvedConcept
        let evidence: String
    }

    init(report: CourtReviewReport, videoURL: URL, resolver: ConceptResolver = ConceptResolver()) {
        self.report = report
        self.videoURL = videoURL
        self.resolver = resolver
        _player = State(initialValue: AVPlayer(url: videoURL))
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 16) {
                RallyIQDetailSection("Mobility", tone: .green) {
                    if report.players.isEmpty {
                        Text("Court not detected — no mobility this session.")
                            .font(.subheadline)
                            .foregroundStyle(RallyIQTheme.secondaryText)
                    } else {
                        VStack(spacing: 10) {
                            ForEach(report.players, id: \.slot) { CourtReviewMobilityRow(player: $0) }
                        }
                    }
                }

                VideoPlayer(player: player)
                    .frame(maxWidth: .infinity)
                    .aspectRatio(videoAspect, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius))
                    .task { await loadVideoAspect() }

                if !report.findings.isEmpty {
                    RallyIQDetailSection("Priorities", tone: .yellow) {
                        VStack(spacing: 8) {
                            ForEach(report.findings, id: \.conceptID) { finding in
                                if let resolved = resolver.resolve(finding.conceptID) {
                                    Button {
                                        prioritySelection = PrioritySelection(resolved: resolved, evidence: evidence(for: finding))
                                    } label: {
                                        PriorityCardRow(title: resolved.concept.title,
                                                        evidence: evidence(for: finding))
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                    }
                }

                RallyIQDetailSection("Coaching cues", tone: .blue) {
                    if report.cues.isEmpty {
                        Text("No coaching cues this session.")
                            .font(.subheadline)
                            .foregroundStyle(RallyIQTheme.secondaryText)
                    } else {
                        VStack(spacing: 8) {
                            ForEach(Array(report.cues.enumerated()), id: \.offset) { _, cue in
                                Button {
                                    seek(to: cue.videoTimeSeconds)
                                } label: {
                                    CourtReviewCueRow(cue: cue)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, RallyIQLayout.screenPadding)
            .padding(.vertical, 20)
        }
        .background(RallyIQTheme.page.ignoresSafeArea())
        .navigationTitle("Court Review")
        .navigationBarTitleDisplayMode(.inline)
        .sheet(item: $prioritySelection) { sel in
            NavigationStack {
                ConceptCardSheet(resolved: sel.resolved, evidence: sel.evidence)
            }
        }
    }

    /// Resolves the player aspect ratio from the recorded video track so portrait takes are
    /// not letterboxed into a hardcoded 16:9 box. Leaves the 16:9 seed in place on failure.
    private func loadVideoAspect() async {
        let asset = AVURLAsset(url: videoURL)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let (naturalSize, transform) = try? await track.load(.naturalSize, .preferredTransform)
        else { return }
        videoAspect = CaptureGeometry.displayAspectRatio(
            naturalSize: naturalSize,
            preferredTransform: transform
        )
    }

    private func seek(to seconds: TimeInterval) {
        player.seek(to: CMTime(seconds: seconds, preferredTimescale: 600),
                    toleranceBefore: .zero, toleranceAfter: .zero)
        player.play()
    }

    private func evidence(for finding: Finding) -> String {
        let unit = finding.reading.unit
        let value = Self.formatMetric(finding.reading.value, unit: unit)
        let good = Self.formatMetric(finding.benchmark.good, unit: unit)
        let aim: String
        switch finding.benchmark.direction {
        case .lower:  aim = "aim ≤ \(good)"
        case .higher: aim = "aim ≥ \(good)"
        case .band:   aim = "aim ≈ \(good)"
        }
        return "\(Self.metricLabel(finding.reading.signalId)): \(value) (\(aim))"
    }

    private static func formatMetric(_ v: Double, unit: String) -> String {
        switch unit {
        case "seconds": return String(format: "%.1fs", v)
        case "fraction": return String(format: "%.0f%%", v * 100)
        default: return String(format: "%.2f", v)
        }
    }

    private static func metricLabel(_ signalId: String) -> String {
        switch signalId {
        case "returnToT": return "Return to T"
        case "tControl": return "T control"
        default: return signalId
        }
    }
}

private struct CourtReviewMobilityRow: View {
    let player: CourtReviewPlayer

    var body: some View {
        HStack {
            Text(player.displayName)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(RallyIQTheme.primaryText)
            Spacer()
            stat(String(format: "%.1f m", player.distanceM), "figure.walk")
            stat(String(format: "T %.0f%%", player.tControlShare * 100), "target")
            stat(player.averageReturnToTSeconds.map { String(format: "%.1fs", $0) } ?? "—",
                 "arrow.uturn.left")
        }
    }

    private func stat(_ text: String, _ symbol: String) -> some View {
        Label(text, systemImage: symbol)
            .font(.caption.weight(.semibold))
            .foregroundStyle(RallyIQTheme.secondaryText)
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background(.thinMaterial, in: Capsule())
    }
}

private struct CourtReviewCueRow: View {
    let cue: CourtReviewCue

    var body: some View {
        HStack(spacing: 10) {
            Text(clock(cue.videoTimeSeconds))
                .font(.caption.monospacedDigit().weight(.semibold))
                .foregroundStyle(RallyIQTheme.secondaryText)
            Image(systemName: cue.conceptID == nil ? "quote.bubble" : "book.closed")
                .foregroundStyle(tint)
            Text(cue.spokenText)
                .font(.subheadline)
                .foregroundStyle(RallyIQTheme.primaryText)
            Spacer()
            Image(systemName: "play.circle")
                .foregroundStyle(RallyIQTheme.secondaryText)
        }
        .padding(10)
        .background(RallyIQTheme.surface, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius))
    }

    private var tint: Color {
        switch cue.isReinforcing {
        case .some(true): return RallyIQTheme.courtGreen
        case .some(false): return RallyIQTheme.tinRed
        case .none: return RallyIQTheme.secondaryText
        }
    }

    private func clock(_ seconds: TimeInterval) -> String {
        let t = Int(seconds.rounded())
        return "\(t / 60):\(String(format: "%02d", t % 60))"
    }
}

private struct PriorityCardRow: View {
    let title: String
    let evidence: String

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "book.closed")
                .foregroundStyle(RallyIQTheme.courtGreen)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.primaryText)
                Text(evidence)
                    .font(.caption)
                    .foregroundStyle(RallyIQTheme.secondaryText)
            }
            Spacer()
            Image(systemName: "chevron.right")
                .foregroundStyle(RallyIQTheme.secondaryText)
        }
        .padding(10)
        .background(RallyIQTheme.surface, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius))
    }
}
