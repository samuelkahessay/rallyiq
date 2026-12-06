import AVFoundation
import SwiftUI
import UIKit

struct LiveCourtCaptureView: View {
    var onSaveRecording: (URL, CalibrationDraft, CourtReviewReport?) -> RallySession?

    @Environment(\.dismiss) private var dismiss
    @State private var engine = LiveVisionEngine(lens: .court)
    @State private var draft = CalibrationDraft()
    @State private var saveErrorMessage: String?
    @State private var seedStableTicks = 0
    @State private var didAutoSeedPlayers = false
    @State private var recordingStartedAt: Date?
    @State private var recordedDurationSeconds: Double = 0

    /// Minimum per-detection confidence before a live detection may seed a player start position.
    private let autoSeedMinimumConfidence = 0.35
    /// Consecutive good detection ticks required before committing an auto-seed — rejects a single
    /// noisy frame while the user is still walking into shot after tapping record.
    private let autoSeedRequiredTicks = 2

    private enum CourtCaptureStage {
        case ready, recording, summary
    }

    /// The stage is derived, not stored: a finished recording means summary, an active
    /// recording means recording, everything else is ready. No second source of truth.
    private var stage: CourtCaptureStage {
        if engine.state.finishedRecordingURL != nil { return .summary }
        if engine.camera.isRecording { return .recording }
        return .ready
    }

    var body: some View {
        GeometryReader { proxy in
            ZStack {
                previewSurface
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                overlayControls(isPortrait: proxy.size.width <= proxy.size.height)
            }
            .onChange(of: proxy.size) { _, _ in syncCaptureOrientation() }
        }
        .background(Color.black.ignoresSafeArea())
        .navigationTitle("Court Capture")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) {
                Button("Cancel") { dismiss() }
            }
        }
        .task {
            syncCaptureOrientation()
            await engine.start()
        }
        .onDisappear { engine.shutdown() }
        .onChange(of: engine.state.playerObservations) { _, _ in
            autoSeedPlayersIfNeeded()
        }
    }

    /// Matches capture orientation to the interface while waiting to record; recording
    /// freezes it (LiveCamera ignores updates while recording), and the summary keeps
    /// whatever the take used.
    private func syncCaptureOrientation() {
        guard stage == .ready else { return }
        engine.camera.setInterfaceOrientation(currentInterfaceOrientation())
    }

    private func currentInterfaceOrientation() -> UIInterfaceOrientation {
        UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first?.interfaceOrientation ?? .portrait
    }

    // MARK: - Overlay chrome

    @ViewBuilder
    private func overlayControls(isPortrait: Bool) -> some View {
        // The 1 Hz TimelineView tick exists solely so the REC clock chip re-renders each
        // second; the rest of the overlay is cheap enough that the extra render is free.
        TimelineView(.periodic(from: .now, by: 1)) { _ in
            VStack {
                statusChips(isPortrait: isPortrait)
                Spacer()
                switch stage {
                case .ready:
                    VStack(spacing: 12) {
                        if engine.camera.canToggleLens {
                            lensToggle
                        }
                        recordControls(isPortrait: isPortrait)
                    }
                case .recording:
                    recordControls(isPortrait: isPortrait)
                case .summary:
                    summaryPanel
                }
            }
            .padding(16)
        }
    }

    private func statusChips(isPortrait: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                if stage == .recording {
                    CourtCaptureChip(
                        text: recordingClock,
                        systemImage: "record.circle.fill",
                        tint: RallyIQTheme.tinRed
                    )
                }
                CourtCaptureChip(
                    text: courtChipText,
                    systemImage: courtChipLocked ? "checkmark.seal.fill" : "scope",
                    tint: courtChipLocked ? RallyIQTheme.courtGreen : nil
                )
                CourtCaptureChip(
                    text: "\(engine.state.playerObservations.count) players",
                    systemImage: "figure.squash",
                    tint: engine.state.playerObservations.count >= 2 ? RallyIQTheme.courtGreen : nil
                )
                Spacer()
            }
            if !autoCourtDetectionAvailable {
                Label(
                    "Automatic Court Lock is not available in this build. After recording, open the Session and tap the court lines.",
                    systemImage: "info.circle"
                )
                .font(.caption.weight(.semibold))
                .foregroundStyle(RallyIQTheme.warning)
            }
            if let message = engine.camera.statusMessage {
                Label(message, systemImage: "exclamationmark.triangle")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.warning)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var courtChipLocked: Bool {
        engine.state.courtFit != nil && !engine.state.courtFitIsRechecking
    }

    /// False when the bundled court keypoint model is missing or can't load, so Court Lock can
    /// never happen on its own and calibration falls back to manual tapping.
    private var autoCourtDetectionAvailable: Bool {
        engine.state.health.modelsAvailable.courtKeypoints
    }

    private var courtChipText: String {
        guard engine.state.courtFit != nil else {
            return autoCourtDetectionAvailable ? "Finding court…" : "Court not locked"
        }
        return engine.state.courtFitIsRechecking ? "Re-checking court…" : "Court locked"
    }

    private var recordingClock: String {
        guard let recordingStartedAt else { return "0:00" }
        let elapsed = Int(Date.now.timeIntervalSince(recordingStartedAt))
        return "\(elapsed / 60):\(String(format: "%02d", elapsed % 60))"
    }

    // MARK: - Ready / recording

    /// 0.5x / 1x back-lens picker. Shown only before recording (the lens freezes once a take
    /// starts) and only when the hardware has an ultra-wide lens (`camera.canToggleLens`). The
    /// court flow opens on 0.5x for the widest court coverage.
    private var lensToggle: some View {
        HStack(spacing: 4) {
            lensSegment(title: "0.5×", isSelected: engine.camera.isUltraWide) {
                engine.camera.setUltraWide(true)
            }
            lensSegment(title: "1×", isSelected: !engine.camera.isUltraWide) {
                engine.camera.setUltraWide(false)
            }
        }
        .padding(4)
        .background(.thinMaterial, in: Capsule())
        .disabled(!engine.camera.canUseCamera)
    }

    private func lensSegment(title: String, isSelected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.caption.weight(.bold))
                .foregroundStyle(isSelected ? RallyIQTheme.onAccent : RallyIQTheme.primaryText)
                .frame(minWidth: 40)
                .padding(.vertical, 6)
                .background {
                    if isSelected {
                        Capsule().fill(RallyIQTheme.courtGreen)
                    }
                }
        }
        .buttonStyle(.plain)
    }

    /// Court analysis (calibration, footpoint mobility) is only honest from a landscape
    /// framing, so recording is hard-gated to landscape: portrait shows a blocking rotate
    /// prompt and disables Record. Rotation is frozen once recording starts, so an in-flight
    /// take that's rotated to portrait keeps its landscape framing.
    private func recordControls(isPortrait: Bool) -> some View {
        let mustRotate = isPortrait && stage == .ready
        return VStack(spacing: 10) {
            if mustRotate {
                Label("Rotate to landscape to record", systemImage: "rotate.right")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.primaryText)
                    .padding(.horizontal, 14)
                     .padding(.vertical, 10)
                     .background(.thinMaterial, in: Capsule())
            }
            if let recordingError = engine.state.lastRecordingError {
                Label(recordingError, systemImage: "exclamationmark.triangle")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.danger)
            }
            Button {
                toggleRecording()
            } label: {
                Label(
                    stage == .recording ? "Stop" : "Record",
                    systemImage: stage == .recording ? "stop.fill" : "record.circle"
                )
                .frame(maxWidth: 320)
            }
            .buttonStyle(RallyIQFlowButtonStyle(tone: stage == .recording ? .tin : .green, isProminent: true))
            .disabled(!engine.camera.canUseCamera || mustRotate)
        }
    }

    // MARK: - Summary

    private var summaryPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Image(systemName: draft.hasPlayerPoints ? "checkmark.circle.fill" : "exclamationmark.triangle")
                    .foregroundStyle(draft.hasPlayerPoints ? RallyIQTheme.success : RallyIQTheme.warning)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Recording ready")
                        .font(.headline)
                        .foregroundStyle(RallyIQTheme.primaryText)
                    Text(summaryLine)
                        .font(.subheadline)
                        .foregroundStyle(RallyIQTheme.secondaryText)
                }
                Spacer()
            }

            if !draft.hasPlayerPoints {
                Label("Couldn't spot both players — you can mark them in the session details before analysis.", systemImage: "info.circle")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.warning)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let saveErrorMessage {
                Label(saveErrorMessage, systemImage: "exclamationmark.triangle")
                    .font(.caption)
                    .foregroundStyle(RallyIQTheme.danger)
            }

            HStack(spacing: 12) {
                Button {
                    retakeRecording()
                } label: {
                    Label("Retake", systemImage: "arrow.counterclockwise")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(RallyIQFlowButtonStyle(tone: .neutral))

                Button {
                    saveRecording()
                } label: {
                    Label("Save", systemImage: "checkmark.circle.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(RallyIQFlowButtonStyle(tone: .green, isProminent: true))
            }
        }
        .padding(14)
        .background(RallyIQTheme.surface, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius))
    }

    private var summaryLine: String {
        let duration = Int(recordedDurationSeconds)
        let clock = "\(duration / 60):\(String(format: "%02d", duration % 60))"
        let court = courtChipLocked ? "court locked" : "court not detected"
        let players = draft.hasPlayerPoints ? "both players spotted" : "players pending"
        return "\(clock) · \(court) · \(players)"
    }

    // MARK: - Actions

    private func toggleRecording() {
        saveErrorMessage = nil
        if engine.camera.isRecording {
            recordedDurationSeconds = recordingStartedAt.map { Date.now.timeIntervalSince($0) } ?? 0
            Task { await engine.endSession() }
        } else {
            seedStableTicks = 0
            recordingStartedAt = .now
            Task { await engine.beginSession() }
        }
    }

    /// Auto-seed both player start positions from live detections during recording, so the user
    /// never lands on a permanently-disabled Save button. Uses the ungated `playerObservations`
    /// stream (not `state.tracking`, which needs a court fit that never locks without a bundled
    /// model). Commits only after `autoSeedRequiredTicks` consecutive good frames.
    private func autoSeedPlayersIfNeeded() {
        guard engine.camera.isRecording, !didAutoSeedPlayers,
              draft.player1InitialPx == nil, draft.player2InitialPx == nil else {
            return
        }
        guard let seed = PlayerStartSeed.seed(
            from: engine.state.playerObservations,
            minimumConfidence: autoSeedMinimumConfidence
        ) else {
            seedStableTicks = 0
            return
        }

        seedStableTicks += 1
        guard seedStableTicks >= autoSeedRequiredTicks else { return }

        draft.player1InitialPx = seed.player1
        draft.player2InitialPx = seed.player2
        let timeMs = engine.state.playerObservationTimeMs
        draft.calibrationTimestampMs = timeMs
        draft.calibrationFrameNumber = Int((Double(timeMs) / 1000 * 30).rounded())
        didAutoSeedPlayers = true
    }

    private func saveRecording() {
        guard let url = engine.state.finishedRecordingURL else { return }

        // A held fit under re-check may belong to a bumped tripod — only seed from a trusted lock.
        if let fit = engine.state.courtFit, !engine.state.courtFitIsRechecking {
            draft.seedAutoDetectedLandmarks(from: fit)
        }

        let base = CourtReviewReport.make(
            recordedAt: .now,
            durationSeconds: recordedDurationSeconds,
            mobility: engine.state.mobility ?? CourtMobilitySnapshot(),
            cues: engine.courtReviewCues,
            player1DisplayName: draft.player1DisplayName,
            player2DisplayName: draft.player2DisplayName
        )

        let courtReview = base.map { report -> CourtReviewReport in
            let assembler = CourtFindingAssembler(
                resolver: ConceptResolver(),
                rules: (try? SignalConceptRules.load()) ?? [:])
            let health = engine.state.health
            return report.withFindings(assembler.findings(
                for: report, playerSlot: .player1,
                calibration: health.calibration, coasting: health.trackingCoasting))
        }

        if onSaveRecording(url, draft, courtReview) != nil {
            dismiss()
        } else {
            saveErrorMessage = "Recording could not be saved."
        }
    }

    private func retakeRecording() {
        saveErrorMessage = nil
        // Auto-seeded points belong to the take being discarded — drop them so the next take
        // re-seeds cleanly.
        if didAutoSeedPlayers {
            draft.player1InitialPx = nil
            draft.player2InitialPx = nil
        }
        seedStableTicks = 0
        didAutoSeedPlayers = false
        recordingStartedAt = nil
        engine.discardFinishedRecording()
    }

    private var previewSurface: some View {
        LiveCourtPreviewSurface(engine: engine, draft: draft)
    }
}

private struct CourtCaptureChip: View {
    var text: String
    var systemImage: String
    var tint: Color?

    var body: some View {
        Label(text, systemImage: systemImage)
            .font(.caption.weight(.semibold))
            .foregroundStyle(tint ?? RallyIQTheme.primaryText)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(.thinMaterial, in: Capsule())
    }
}

private struct LiveCourtPreviewSurface: View {
    var engine: LiveVisionEngine
    var draft: CalibrationDraft

    var body: some View {
        GeometryReader { proxy in
            let sourceSize = engine.camera.videoSize
            let videoRect = LiveOverlayProjection.fittedRect(for: sourceSize, in: proxy.size)
            let observations = engine.state.playerObservations.map(LivePlayerObservation.init(detection:))

            ZStack {
                Color.black

                if engine.camera.canUseCamera {
                    CourtCameraPreview(session: engine.camera.session, rotationAngle: engine.camera.rotationAngle)
                        .frame(width: videoRect.width, height: videoRect.height)
                        .position(x: videoRect.midX, y: videoRect.midY)
                        .allowsHitTesting(false)
                } else {
                    ProgressView()
                        .tint(.white)
                        .position(x: videoRect.midX, y: videoRect.midY)
                }

                CourtReferenceOverlay()
                    .stroke(.white.opacity(0.65), style: StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))
                    .frame(width: videoRect.width, height: videoRect.height)
                    .position(x: videoRect.midX, y: videoRect.midY)
                    .allowsHitTesting(false)

                CourtOverlayView(calibration: engine.state.courtFit, sourceSize: sourceSize)
                    .allowsHitTesting(false)

                if let tracking = engine.state.tracking, !tracking.players.isEmpty {
                    CourtPlayersOverlayView(snapshot: tracking, sourceSize: sourceSize, videoRect: videoRect)
                        .allowsHitTesting(false)
                } else {
                    LivePlayerObservationOverlay(observations: observations, sourceSize: sourceSize, videoRect: videoRect)
                        .allowsHitTesting(false)
                }

                if let point = draft.player1InitialPx {
                    LiveCaptureMarker(label: "P1", tint: RallyIQTheme.courtGreen)
                        .position(LiveOverlayProjection.viewPoint(forPixelPoint: point, sourceSize: sourceSize, in: videoRect))
                }
                if let point = draft.player2InitialPx {
                    LiveCaptureMarker(label: "P2", tint: RallyIQTheme.tinRed)
                        .position(LiveOverlayProjection.viewPoint(forPixelPoint: point, sourceSize: sourceSize, in: videoRect))
                }

                VStack {
                    Spacer()
                    if !engine.state.courtDebugLine.isEmpty {
                        Text(engine.state.courtDebugLine)
                            .font(.system(.caption2, design: .monospaced).weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
                    }
                    if let mobility = engine.state.mobility, !mobility.isEmpty {
                        Text(Self.mobilityLine(for: mobility))
                            .font(.system(.caption2, design: .monospaced).weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
                            .padding(.top, 2)
                    }
                    if let cue = engine.coaching.lastCue {
                        // The book icon marks a cue that traces to a coaching concept
                        // (and its linked drills) rather than a one-off observation.
                        Label(cue.spokenText, systemImage: cue.conceptID == nil ? "quote.bubble" : "book.closed")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(.black.opacity(0.6), in: Capsule())
                            .padding(.top, 2)
                    }
                }
                .padding(.bottom, 84)
            }
        }
    }

    /// One compact line of live mobility per player, e.g. "P1 12.3m T41% ret1.2s · P2 9.8m T22% ret—".
    static func mobilityLine(for mobility: CourtMobilitySnapshot) -> String {
        mobility.players.map { player in
            let slot = player.slot == .player1 ? "P1" : "P2"
            let distance = String(format: "%.1fm", player.distanceM)
            let control = String(format: "T%.0f%%", player.tControlShare * 100)
            let ret = player.latestReturnToTSeconds.map { String(format: "ret%.1fs", $0) } ?? "ret—"
            return "\(slot) \(distance) \(control) \(ret)"
        }.joined(separator: " · ")
    }
}

private struct CourtCameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    var rotationAngle: CGFloat

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.configure(session: session, rotationAngle: rotationAngle)
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {
        uiView.configure(session: session, rotationAngle: rotationAngle)
    }

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        private var rotationAngle: CGFloat = 0

        func configure(session: AVCaptureSession, rotationAngle: CGFloat) {
            self.rotationAngle = rotationAngle
            previewLayer.session = session
            previewLayer.videoGravity = .resizeAspect
            applyConnectionSettings()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            applyConnectionSettings()
        }

        /// The connection can be nil until the layer joins the hierarchy, so this also runs
        /// from `layoutSubviews`.
        private func applyConnectionSettings() {
            guard let connection = previewLayer.connection else { return }
            if connection.isVideoRotationAngleSupported(rotationAngle) {
                connection.videoRotationAngle = rotationAngle
            }
        }
    }
}

private struct LivePlayerObservationOverlay: View {
    var observations: [LivePlayerObservation]
    var sourceSize: CGSize
    var videoRect: CGRect

    var body: some View {
        ZStack {
            ForEach(observations) { observation in
                let rect = LiveOverlayProjection.viewRect(
                    forPixelRect: observation.pixelRect,
                    sourceSize: sourceSize,
                    in: videoRect
                )
                let footpoint = LiveOverlayProjection.viewPoint(
                    forPixelPoint: observation.footpoint,
                    sourceSize: sourceSize,
                    in: videoRect
                )

                RoundedRectangle(cornerRadius: 6)
                    .stroke(observation.tint, lineWidth: 3)
                    .frame(width: rect.width, height: rect.height)
                    .position(x: rect.midX, y: rect.midY)

                Circle()
                    .fill(observation.tint)
                    .frame(width: 10, height: 10)
                    .overlay(Circle().stroke(.white, lineWidth: 1.5))
                    .position(footpoint)

                Text(observation.displayText)
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(RallyIQTheme.onAccent)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4)
                    .background(observation.tint, in: Capsule())
                    .position(x: rect.minX + 28, y: max(videoRect.minY + 14, rect.minY - 12))
            }
        }
    }
}

struct LivePlayerObservation: Identifiable, Equatable, Sendable {
    var id: String
    var label: String
    var pixelRect: CGRect
    var footpoint: CourtPoint
    var confidence: Double

    init(id: String, label: String, pixelRect: CGRect, footpoint: CourtPoint, confidence: Double) {
        self.id = id
        self.label = label
        self.pixelRect = pixelRect
        self.footpoint = footpoint
        self.confidence = confidence
    }

    init(detection: CourtPlayerDetection) {
        self.init(
            id: detection.id,
            label: detection.label,
            pixelRect: detection.pixelRect,
            footpoint: detection.footpoint,
            confidence: detection.confidence
        )
    }

    var displayText: String {
        "\(label) \(Int((confidence * 100).rounded()))%"
    }

    var tint: Color {
        label == "P1" ? RallyIQTheme.courtGreen : RallyIQTheme.tinRed
    }
}

private struct CourtReferenceOverlay: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        let shortLineY = rect.minY + rect.height * 0.55
        let serviceLineY = rect.minY + rect.height * 0.78
        let centerX = rect.midX

        path.move(to: CGPoint(x: rect.minX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
        path.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
        path.closeSubpath()

        path.move(to: CGPoint(x: rect.minX, y: shortLineY))
        path.addLine(to: CGPoint(x: rect.maxX, y: shortLineY))
        path.move(to: CGPoint(x: centerX, y: shortLineY))
        path.addLine(to: CGPoint(x: centerX, y: rect.maxY))
        path.move(to: CGPoint(x: rect.minX, y: serviceLineY))
        path.addLine(to: CGPoint(x: rect.maxX, y: serviceLineY))

        return path
    }
}

private struct LiveCaptureMarker: View {
    var label: String
    var tint: Color

    var body: some View {
        ZStack {
            Circle()
                .fill(tint)
            Circle()
                .stroke(.white, lineWidth: 2)
            Text(label)
                .font(.caption2.weight(.bold))
                .foregroundStyle(RallyIQTheme.onAccent)
                .minimumScaleFactor(0.7)
        }
        .frame(width: 28, height: 28)
        .shadow(color: .black.opacity(0.35), radius: 3, x: 0, y: 1)
    }
}

#Preview {
    NavigationStack {
        LiveCourtCaptureView { _, _, _ in
            RallySession(
                id: UUID(),
                originalFilename: "Live court capture.mov",
                videoRelativePath: "Videos/live.mov",
                createdAt: .now,
                updatedAt: .now,
                status: .needsCalibration,
                durationSeconds: nil
            )
        }
    }
}
