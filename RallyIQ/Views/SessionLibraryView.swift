import SwiftUI

struct SessionLibraryView: View {
    var sessions: [RallySession]
    var isLoadingSessions: Bool
    var errorMessage: String?
    var onRecordVideo: () -> Void
    var onImportVideo: () -> Void
    var onExportData: () async -> URL?
    var videoURL: (RallySession) -> URL
    var onSaveCalibration: (CalibrationDraft, RallySession) -> RallySession?
    var courtReview: (RallySession) -> CourtReviewReport?

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 18) {
                SessionsHeader(
                    onRecordVideo: onRecordVideo,
                    onImportVideo: onImportVideo
                )

                if let errorMessage {
                    Label(errorMessage, systemImage: "exclamationmark.triangle")
                        .font(.subheadline)
                        .foregroundStyle(RallyIQTheme.danger)
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(RallyIQTheme.tinRedSoft, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius))
                }

                SessionsCaptureQualityStrip(sessions: sessions)

                RallyIQSectionLabel("Sessions", tone: .blue)

                if isLoadingSessions {
                    RallyIQInstrumentCard {
                        ProgressView()
                            .frame(maxWidth: .infinity, minHeight: 96)
                    }
                } else if sessions.isEmpty {
                    ContentUnavailableView("No sessions", systemImage: "video")
                        .frame(maxWidth: .infinity, minHeight: 160)
                        .padding(16)
                        .background(RallyIQTheme.surface, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius))
                } else {
                    ForEach(sessions) { session in
                        NavigationLink {
                            SessionDetailView(
                                session: session,
                                videoURL: videoURL(session),
                                onSaveCalibration: onSaveCalibration,
                                courtReview: courtReview
                            )
                        } label: {
                            SessionCard(session: session)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.top, 20)
            .padding(.bottom, 24)
        }
        .contentMargins(.bottom, RallyIQLayout.bottomContentInset, for: .scrollContent)
        .background(RallyIQTheme.page.ignoresSafeArea())
        .navigationTitle("Sessions")
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button(action: onRecordVideo) {
                    Label("Record", systemImage: "camera")
                }

                Button(action: onImportVideo) {
                    Label("Import", systemImage: "square.and.arrow.down")
                }

                ExportDataButton(makeBundle: onExportData, invalidationToken: exportInvalidationToken)
            }
        }
    }

    /// A cheap fingerprint of the session tree; when it changes (record / import / edit) the
    /// export button drops any bundle it built for the previous state so the next tap rebuilds.
    private var exportInvalidationToken: String {
        let latest = sessions.map(\.updatedAt).max() ?? .distantPast
        return "\(sessions.count)@\(latest.timeIntervalSince1970)"
    }
}

/// First tap builds the zip (can take a while with many videos); the button then becomes a
/// ShareLink for the built bundle. Two-stage by necessity: ShareLink needs its item up front,
/// and the zip shouldn't be built until asked for.
private struct ExportDataButton: View {
    var makeBundle: () async -> URL?
    /// Fingerprint of the current session tree. A bundle built for an older token is stale
    /// (e.g. a session was recorded after the zip was built), so the button falls back to a
    /// rebuild instead of sharing outdated training data.
    var invalidationToken: String
    @State private var bundleURL: URL?
    @State private var builtToken: String?
    @State private var isBuilding = false

    var body: some View {
        if let bundleURL, builtToken == invalidationToken {
            ShareLink(item: bundleURL) {
                Label("Share Export", systemImage: "square.and.arrow.up.fill")
            }
        } else if isBuilding {
            ProgressView()
        } else {
            Button {
                isBuilding = true
                let token = invalidationToken
                Task {
                    let url = await makeBundle()
                    bundleURL = url
                    builtToken = token
                    isBuilding = false
                }
            } label: {
                Label("Export Data", systemImage: "square.and.arrow.up")
            }
        }
    }
}

private struct SessionsHeader: View {
    var onRecordVideo: () -> Void
    var onImportVideo: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 14) {
                VStack(alignment: .leading, spacing: 7) {
                    RallyIQSectionLabel("Library", tone: .blue)
                    Text("Sessions")
                        .font(.largeTitle.weight(.bold))
                        .foregroundStyle(RallyIQTheme.primaryText)
                    Text("Record or import a session, mark the court, and review what the on-device court coach found.")
                        .font(.subheadline)
                        .foregroundStyle(RallyIQTheme.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                RallyIQCalibrationBadge(label: "Capture", value: "court-first", tone: .green)
            }

            HStack(spacing: 10) {
                Button(action: onRecordVideo) {
                    Label("Record", systemImage: "camera")
                }
                .buttonStyle(.borderedProminent)

                Button(action: onImportVideo) {
                    Label("Import", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.bordered)
            }
        }
    }
}

private struct SessionsCaptureQualityStrip: View {
    var sessions: [RallySession]

    var body: some View {
        RallyIQInstrumentCard {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    RallyIQSectionLabel("Capture Quality · Last 10", tone: .green)
                    Spacer()
                    RallyIQSessionQualityPill(qualityLabel, tone: qualityTone)
                }

                HStack(spacing: 10) {
                    RallyIQMetricTile(label: "Calibrated", value: "\(calibratedCount)", footnote: "sessions", tone: .green)
                    RallyIQMetricTile(label: "Landmarks", value: landmarkLabel, footnote: "visible avg", tone: .blue)
                    RallyIQMetricTile(label: "Reviewed", value: "\(reviewedCount)", footnote: "on device", tone: .yellow)
                }

                RallyIQTickScale(value: qualityScore, tone: qualityTone)
            }
        }
    }

    private var recentSessions: [RallySession] {
        Array(sessions.prefix(10))
    }

    private var calibratedCount: Int {
        recentSessions.filter { $0.status == .calibrated }.count
    }

    private var reviewedCount: Int {
        recentSessions.filter { $0.courtReviewFilename != nil }.count
    }

    private var landmarkLabel: String {
        let counts = recentSessions.compactMap { $0.calibrationDraft?.visibleLandmarkCount }
        guard !counts.isEmpty else { return "--" }
        let average = Double(counts.reduce(0, +)) / Double(counts.count)
        return average.formatted(.number.precision(.fractionLength(1)))
    }

    private var qualityScore: Double {
        guard !recentSessions.isEmpty else { return 0.36 }
        return min(1, Double(calibratedCount + reviewedCount) / Double(recentSessions.count * 2))
    }

    private var qualityLabel: String {
        if recentSessions.isEmpty {
            return "Starter"
        }
        if qualityScore > 0.72 {
            return "Stable"
        }
        if qualityScore > 0.42 {
            return "Mixed"
        }
        return "Needs setup"
    }

    private var qualityTone: RallyIQTone {
        if qualityScore > 0.72 {
            return .green
        }
        if qualityScore > 0.42 {
            return .yellow
        }
        return .tin
    }
}

private struct SessionCard: View {
    var session: RallySession

    var body: some View {
        RallyIQInstrumentCard {
            HStack(alignment: .top, spacing: 14) {
                RallyIQCourtMapView(
                    variant: hasCourtReview ? .rally : .serviceBox,
                    showsHeat: hasCourtReview
                )
                .frame(width: 86)

                VStack(alignment: .leading, spacing: 8) {
                    HStack(alignment: .firstTextBaseline) {
                        Text(session.originalFilename)
                            .font(.headline)
                            .foregroundStyle(RallyIQTheme.primaryText)
                            .lineLimit(2)
                        Spacer()
                        RallyIQSessionQualityPill(statusLabel, tone: statusTone)
                    }

                    Text(session.createdAt, format: .dateTime.month(.abbreviated).day().year().hour().minute())
                        .font(.caption)
                        .foregroundStyle(RallyIQTheme.secondaryText)

                    HStack(spacing: 6) {
                        RallyIQSessionQualityPill(calibrationLabel, tone: calibrationTone, systemImage: "viewfinder")
                        if let duration = formattedDuration {
                            RallyIQSessionQualityPill(duration, tone: .neutral, systemImage: "clock")
                        }
                    }
                }
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var hasCourtReview: Bool {
        session.courtReviewFilename != nil
    }

    private var statusLabel: String {
        session.status.displayName
    }

    private var statusTone: RallyIQTone {
        switch session.status {
        case .needsCalibration:
            return .blue
        case .calibrated:
            return .green
        }
    }

    private var calibrationLabel: String {
        session.calibrationDraft?.calibrationQuality.displayName ?? "Needs setup"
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

    private var formattedDuration: String? {
        guard let durationSeconds = session.durationSeconds else {
            return nil
        }
        let minutes = Int(durationSeconds / 60)
        return "\(minutes)m"
    }
}

#Preview("Loaded") {
    NavigationStack {
        SessionLibraryView(
            sessions: [
                RallySession(
                    id: UUID(),
                    originalFilename: "practice.mov",
                    videoRelativePath: "Videos/practice.mov",
                    createdAt: .now,
                    updatedAt: .now,
                    status: .needsCalibration,
                    durationSeconds: nil
                )
            ],
            isLoadingSessions: false,
            errorMessage: nil,
            onRecordVideo: {},
            onImportVideo: {},
            onExportData: { nil },
            videoURL: { _ in URL(fileURLWithPath: "/tmp/practice.mov") },
            onSaveCalibration: { _, session in session },
            courtReview: { _ in nil }
        )
    }
}

#Preview("Loading") {
    NavigationStack {
        SessionLibraryView(
            sessions: [],
            isLoadingSessions: true,
            errorMessage: nil,
            onRecordVideo: {},
            onImportVideo: {},
            onExportData: { nil },
            videoURL: { _ in URL(fileURLWithPath: "/tmp/practice.mov") },
            onSaveCalibration: { _, session in session },
            courtReview: { _ in nil }
        )
    }
}
