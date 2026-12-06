import AVKit
import SwiftUI

struct SessionDetailView: View {
    @State private var session: RallySession
    @State private var isPortraitVideo = false

    var videoURL: URL
    var onSaveCalibration: (CalibrationDraft, RallySession) -> RallySession?
    var courtReview: (RallySession) -> CourtReviewReport?
    var conceptResolver: ConceptResolver

    init(
        session: RallySession,
        videoURL: URL,
        onSaveCalibration: @escaping (CalibrationDraft, RallySession) -> RallySession?,
        courtReview: @escaping (RallySession) -> CourtReviewReport?,
        conceptResolver: ConceptResolver = ConceptResolver()
    ) {
        _session = State(initialValue: session)
        self.videoURL = videoURL
        self.onSaveCalibration = onSaveCalibration
        self.courtReview = courtReview
        self.conceptResolver = conceptResolver
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 16) {
                sessionSection
                if !videoFileExists {
                    missingVideoBanner
                }
                calibrationSection
                if let courtReviewReport = courtReview(session) {
                    courtReviewSection(courtReviewReport)
                }
            }
            .padding(.horizontal, RallyIQLayout.screenPadding)
            .padding(.top, 20)
            .padding(.bottom, 24)
        }
        .contentMargins(.bottom, RallyIQLayout.bottomContentInset, for: .scrollContent)
        .background(RallyIQTheme.page.ignoresSafeArea())
        .navigationTitle(session.originalFilename)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                if videoFileExists {
                    ShareLink(item: videoURL, preview: SharePreview(session.originalFilename))
                }
            }
        }
        .task {
            // Skip the orientation probe entirely when there's no local file -- AVURLAsset
            // would just fail the same `try?` loads probeVideoOrientation already guards, but
            // there's no point spinning up an asset load we know can't succeed.
            guard videoFileExists else { return }
            await probeVideoOrientation()
        }
    }

    /// `true` once this device actually has the video bytes on disk. A session synced in via
    /// CloudKit (Task 4/5's video-never-syncs design: only metadata + stripped analysis sync,
    /// never the video asset itself) can have a fully valid manifest entry with no local video
    /// at all -- `videoURL` still resolves to a path, it just points at nothing. The two
    /// video-backed destinations built from THIS path (`CalibrationView`, `CourtReviewView`)
    /// construct an `AVPlayer`/`AVURLAsset` unconditionally, which degrades to a silent
    /// black/frozen player rather than an error -- so this flag gates those destinations (and
    /// the raw-video `ShareLink`) with an explicit "video is on another device" state instead
    /// of letting the user tap into a dead end.
    private var videoFileExists: Bool {
        FileManager.default.fileExists(atPath: videoURL.path)
    }

    private var missingVideoBanner: some View {
        RallyIQStatusBanner(
            message: "This session was synced from iCloud, but videos stay on the device that recorded them. Open this session on that device to calibrate, review, or play it.",
            systemImage: "icloud.slash",
            tone: .blue
        )
    }

    private var sessionSection: some View {
        RallyIQDetailSection("Session", tone: statusTone) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    RallyIQSessionQualityPill(session.status.displayName, tone: statusTone, systemImage: statusIconName)
                    Spacer()
                    if let duration = formattedDuration {
                        RallyIQSessionQualityPill(duration, tone: .neutral, systemImage: "clock")
                    }
                }

                RallyIQInfoRow(
                    label: "Created",
                    value: session.createdAt.formatted(.dateTime.month(.abbreviated).day().year().hour().minute()),
                    systemImage: "calendar",
                    tone: .blue
                )
            }
        }
    }

    private func courtReviewSection(_ report: CourtReviewReport) -> some View {
        RallyIQDetailSection("Court Review", tone: .green) {
            if videoFileExists {
                NavigationLink {
                    CourtReviewView(report: report, videoURL: videoURL, resolver: conceptResolver)
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("On-device review")
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(RallyIQTheme.primaryText)
                            Text(report.teaser)
                                .font(.caption)
                                .foregroundStyle(RallyIQTheme.secondaryText)
                        }
                        Spacer()
                        Image(systemName: "chevron.right")
                            .foregroundStyle(RallyIQTheme.secondaryText)
                    }
                }
                .buttonStyle(.plain)
            } else {
                RallyIQActionRow(
                    title: "Video is on another device",
                    subtitle: report.teaser,
                    systemImage: "icloud.slash",
                    tone: .neutral,
                    showsChevron: false
                )
            }
        }
    }

    private var calibrationSection: some View {
        RallyIQDetailSection("Calibration", tone: calibrationTone) {
            VStack(alignment: .leading, spacing: 12) {
                if videoFileExists {
                    NavigationLink {
                        CalibrationView(
                            session: session,
                            videoURL: videoURL,
                            onSave: { draft in
                                if let updated = onSaveCalibration(draft, session) {
                                    session = updated
                                }
                            }
                        )
                    } label: {
                        RallyIQActionRow(
                            title: calibrationLabel,
                            subtitle: "Mark court landmarks and player starting positions.",
                            systemImage: "scope",
                            tone: calibrationTone
                        )
                    }
                    .buttonStyle(.plain)
                } else {
                    RallyIQActionRow(
                        title: "Video is on another device",
                        subtitle: "Calibration needs the local video. It'll be available once this session's video is on this device.",
                        systemImage: "icloud.slash",
                        tone: .neutral,
                        showsChevron: false
                    )
                }

                if isPortraitVideo {
                    Label("Recorded in portrait — court analysis works best with landscape video.", systemImage: "rectangle.portrait.rotate")
                        .font(.subheadline)
                        .foregroundStyle(RallyIQTheme.warning)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if let draft = session.calibrationDraft {
                    Divider()
                    RallyIQInfoRow(label: "Landmarks", value: "\(draft.visibleLandmarkCount)/10", systemImage: "viewfinder", tone: .blue)
                    RallyIQInfoRow(label: "Players", value: draft.hasPlayerPoints ? "Set" : "Pending", systemImage: "figure.squash", tone: draft.hasPlayerPoints ? .green : .yellow)
                    RallyIQInfoRow(label: "Quality", value: draft.calibrationQuality.displayName, systemImage: "checkmark.seal", tone: calibrationTone)
                }
            }
        }
    }

    private var calibrationLabel: String {
        guard let draft = session.calibrationDraft else {
            return "Needs calibration"
        }
        if draft.isReadyForFit {
            return "Ready"
        }
        return draft.hasPlayerPoints ? draft.calibrationQuality.displayName : "Draft"
    }

    private var formattedDuration: String? {
        guard let durationSeconds = session.durationSeconds else {
            return nil
        }
        let minutes = Int(durationSeconds / 60)
        return "\(minutes)m"
    }

    private var statusTone: RallyIQTone {
        switch session.status {
        case .calibrated:
            return .green
        case .needsCalibration:
            return .blue
        }
    }

    private var statusIconName: String {
        switch session.status {
        case .calibrated:
            return "checkmark.circle.fill"
        case .needsCalibration:
            return "scope"
        }
    }

    private var calibrationTone: RallyIQTone {
        switch session.calibrationDraft?.calibrationQuality {
        case .full:
            return .green
        case .degraded:
            return .yellow
        case .insufficient:
            return .tin
        case nil:
            return session.calibrationDraft == nil ? .blue : .green
        }
    }

    private func probeVideoOrientation() async {
        let asset = AVURLAsset(url: videoURL)
        guard let track = try? await asset.loadTracks(withMediaType: .video).first,
              let naturalSize = try? await track.load(.naturalSize),
              let preferredTransform = try? await track.load(.preferredTransform) else {
            return
        }
        isPortraitVideo = CaptureGeometry.isPortrait(
            naturalSize: naturalSize,
            preferredTransform: preferredTransform
        )
    }
}

#Preview {
    NavigationStack {
        SessionDetailView(
            session: RallySession(
                id: UUID(),
                originalFilename: "practice.mov",
                videoRelativePath: "Videos/practice.mov",
                createdAt: .now,
                updatedAt: .now,
                status: .calibrated,
                durationSeconds: nil
            ),
            videoURL: URL(fileURLWithPath: "/tmp/practice.mov"),
            onSaveCalibration: { _, session in session },
            courtReview: { _ in nil }
        )
    }
}
