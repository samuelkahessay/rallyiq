import AVFoundation
import AVKit
import SwiftUI

struct CalibrationView: View {
    var session: RallySession
    var videoURL: URL
    var onSave: (CalibrationDraft) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var draft: CalibrationDraft
    @State private var activeStep: CalibrationCaptureStep
    @State private var player: AVPlayer
    @State private var durationSeconds: Double = 1
    @State private var selectedTimestampSeconds: Double
    @State private var videoSize = CGSize(width: 1920, height: 1080)
    @State private var nominalFrameRate = 30.0

    init(session: RallySession, videoURL: URL, onSave: @escaping (CalibrationDraft) -> Void) {
        self.session = session
        self.videoURL = videoURL
        self.onSave = onSave

        let initialDraft = session.calibrationDraft ?? CalibrationDraft()
        _draft = State(initialValue: initialDraft)
        _activeStep = State(initialValue: CalibrationCaptureStep.firstIncomplete(in: initialDraft))
        _player = State(initialValue: AVPlayer(url: videoURL))
        _selectedTimestampSeconds = State(initialValue: Double(initialDraft.calibrationTimestampMs) / 1_000)
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 16) {
                RallyIQInstrumentCard(padding: 10) {
                VideoCalibrationCanvas(
                    player: player,
                    videoSize: videoSize,
                    draft: draft,
                    activeStep: activeStep,
                    onTap: assignActiveStep(to:)
                )
                .frame(maxWidth: .infinity)
                }

                RallyIQDetailSection("Frame", tone: .blue) {
                    VStack(alignment: .leading, spacing: 12) {
                        Slider(
                            value: $selectedTimestampSeconds,
                            in: 0...max(durationSeconds, 1),
                            step: 1 / max(nominalFrameRate, 1)
                        )
                        .tint(RallyIQTheme.accent)

                        HStack {
                            Label(timestampLabel, systemImage: "film")
                            Spacer()
                            Label("Frame \(draft.calibrationFrameNumber)", systemImage: "number")
                        }
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(RallyIQTheme.secondaryText)
                    }
                }

                RallyIQDetailSection("Capture", tone: captureTone) {
                    VStack(alignment: .leading, spacing: 14) {
                        HStack(alignment: .top, spacing: 12) {
                            Image(systemName: activeStep.systemImage)
                                .font(.headline.weight(.semibold))
                                .foregroundStyle(captureTone.color)
                                .frame(width: 34, height: 34)
                                .background(captureTone.softColor, in: Circle())

                            VStack(alignment: .leading, spacing: 4) {
                                Text(activeStep.title)
                                    .font(.headline)
                                    .foregroundStyle(RallyIQTheme.primaryText)
                                Text(statusLine)
                                    .font(.subheadline)
                                    .foregroundStyle(RallyIQTheme.secondaryText)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }

                        HStack(spacing: 10) {
                            Button("Back", systemImage: "arrow.uturn.backward") {
                                activeStep = activeStep.previous
                            }
                            .buttonStyle(RallyIQFlowButtonStyle(tone: .neutral))
                            .disabled(activeStep == CalibrationCaptureStep.allSteps.first)

                            Button("Skip", systemImage: "forward") {
                                skipActiveLandmark()
                            }
                            .buttonStyle(RallyIQFlowButtonStyle(tone: .yellow))
                            .disabled(!activeStep.canSkip)

                            Button("Next", systemImage: "arrow.forward") {
                                activeStep = activeStep.next
                            }
                            .buttonStyle(RallyIQFlowButtonStyle(tone: .blue))
                            .disabled(activeStep == CalibrationCaptureStep.allSteps.last)
                        }
                    }
                }

                RallyIQDetailSection("Landmarks", tone: .green) {
                    VStack(spacing: 10) {
                        ForEach(CalibrationLandmark.allCases) { landmark in
                            LandmarkStatusRow(
                                landmark: landmark,
                                index: CalibrationLandmark.allCases.firstIndex(of: landmark).map { $0 + 1 } ?? 0,
                                point: draft.point(for: landmark),
                                isActive: activeStep == .landmark(landmark)
                            )
                            .contentShape(Rectangle())
                            .onTapGesture {
                                activeStep = .landmark(landmark)
                            }

                            Divider()
                        }
                    }
                }

                RallyIQDetailSection("Players", tone: .yellow) {
                    VStack(alignment: .leading, spacing: 12) {
                        PlayerPointRow(title: "Player 1", point: draft.player1InitialPx, isActive: activeStep == .player1)
                            .contentShape(Rectangle())
                            .onTapGesture {
                                activeStep = .player1
                            }
                        PlayerPointRow(title: "Player 2", point: draft.player2InitialPx, isActive: activeStep == .player2)
                            .contentShape(Rectangle())
                            .onTapGesture {
                                activeStep = .player2
                            }

                        Divider()

                        TextField("Player 1 name", text: $draft.player1DisplayName)
                            .textInputAutocapitalization(.words)
                            .textFieldStyle(.roundedBorder)
                        TextField("Player 2 name", text: $draft.player2DisplayName)
                            .textInputAutocapitalization(.words)
                            .textFieldStyle(.roundedBorder)
                        Picker("You", selection: $draft.userPlayerID) {
                            Text(playerName(draft.player1DisplayName, fallback: "Player 1")).tag(UserPlayerID.player1)
                            Text(playerName(draft.player2DisplayName, fallback: "Player 2")).tag(UserPlayerID.player2)
                        }
                        .pickerStyle(.segmented)
                    }
                }
            }
            .padding(.horizontal, RallyIQLayout.screenPadding)
            .padding(.top, 16)
            .padding(.bottom, 24)
        }
        .contentMargins(.bottom, RallyIQLayout.bottomContentInset, for: .scrollContent)
        .background(RallyIQTheme.page.ignoresSafeArea())
        .navigationTitle(session.originalFilename)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .confirmationAction) {
                Button(draft.hasPlayerPoints ? "Save" : "Save Draft") {
                    onSave(draft)
                    dismiss()
                }
            }
        }
        .task {
            await loadVideoMetadata()
            seekPlayer()
        }
        .onChange(of: selectedTimestampSeconds) { _, newValue in
            updateFrameMetadata(for: newValue)
            seekPlayer()
        }
    }

    private var captureTone: RallyIQTone {
        if draft.hasPlayerPoints {
            return .green
        }
        return activeStep.canSkip ? .yellow : .blue
    }

    private var timestampLabel: String {
        let totalSeconds = Int(selectedTimestampSeconds.rounded())
        return "\(totalSeconds / 60):\(String(format: "%02d", totalSeconds % 60))"
    }

    private var statusLine: String {
        let players = draft.hasPlayerPoints ? "players set" : "players pending"
        let status = draft.hasPlayerPoints ? draft.calibrationQuality.displayName.lowercased() : "needs player marks"
        return "\(draft.visibleLandmarkCount)/10 landmarks, \(players), \(status)"
    }

    private func assignActiveStep(to point: CourtPoint) {
        switch activeStep {
        case .landmark(let landmark):
            draft.setPoint(point, for: landmark)
        case .player1:
            draft.player1InitialPx = point
        case .player2:
            draft.player2InitialPx = point
        }
        draft.calibrationSource = .manualTap

        activeStep = CalibrationCaptureStep.firstIncomplete(after: activeStep, in: draft)
    }

    private func skipActiveLandmark() {
        guard case .landmark(let landmark) = activeStep else {
            return
        }

        draft.skipLandmark(landmark)
        activeStep = activeStep.next
    }

    @MainActor
    private func loadVideoMetadata() async {
        let asset = AVURLAsset(url: videoURL)
        do {
            let duration = try await asset.load(.duration).seconds
            if duration.isFinite, duration > 0 {
                durationSeconds = duration
            }

            guard let videoTrack = try await asset.loadTracks(withMediaType: .video).first else {
                return
            }

            nominalFrameRate = Double(try await videoTrack.load(.nominalFrameRate))
            let naturalSize = try await videoTrack.load(.naturalSize)
            let preferredTransform = try await videoTrack.load(.preferredTransform)
            let transformedSize = naturalSize.applying(preferredTransform)
            let normalizedSize = CGSize(width: abs(transformedSize.width), height: abs(transformedSize.height))
            if normalizedSize.width > 0, normalizedSize.height > 0 {
                videoSize = normalizedSize
            }
        } catch {
            durationSeconds = max(durationSeconds, 1)
        }
    }

    private func updateFrameMetadata(for timestampSeconds: Double) {
        draft.calibrationTimestampMs = Int((timestampSeconds * 1_000).rounded())
        draft.calibrationFrameNumber = Int((timestampSeconds * nominalFrameRate).rounded())
    }

    private func seekPlayer() {
        player.pause()
        let time = CMTime(seconds: selectedTimestampSeconds, preferredTimescale: 600)
        player.seek(to: time, toleranceBefore: .zero, toleranceAfter: .zero)
    }

    private func playerName(_ name: String, fallback: String) -> String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? fallback : trimmed
    }
}

private enum CalibrationCaptureStep: Hashable {
    case landmark(CalibrationLandmark)
    case player1
    case player2

    static let allSteps: [CalibrationCaptureStep] =
        CalibrationLandmark.allCases.map { .landmark($0) } + [.player1, .player2]

    var title: String {
        switch self {
        case .landmark(let landmark):
            return landmark.displayName
        case .player1:
            return "Player 1 start"
        case .player2:
            return "Player 2 start"
        }
    }

    var systemImage: String {
        switch self {
        case .landmark:
            return "scope"
        case .player1, .player2:
            return "figure.squash"
        }
    }

    var canSkip: Bool {
        if case .landmark = self {
            return true
        }
        return false
    }

    var next: CalibrationCaptureStep {
        guard let index = Self.allSteps.firstIndex(of: self),
              index < Self.allSteps.index(before: Self.allSteps.endIndex) else {
            return self
        }
        return Self.allSteps[index + 1]
    }

    var previous: CalibrationCaptureStep {
        guard let index = Self.allSteps.firstIndex(of: self), index > 0 else {
            return self
        }
        return Self.allSteps[index - 1]
    }

    static func firstIncomplete(in draft: CalibrationDraft) -> CalibrationCaptureStep {
        firstIncomplete(after: nil, in: draft)
    }

    static func firstIncomplete(after step: CalibrationCaptureStep?, in draft: CalibrationDraft) -> CalibrationCaptureStep {
        let steps = allSteps
        let startIndex = step.flatMap { steps.firstIndex(of: $0).map { $0 + 1 } } ?? 0
        let orderedSteps = steps[startIndex...] + steps[..<startIndex]
        return orderedSteps.first { !$0.isComplete(in: draft) } ?? step ?? steps[0]
    }

    private func isComplete(in draft: CalibrationDraft) -> Bool {
        switch self {
        case .landmark(let landmark):
            return draft.point(for: landmark) != nil
        case .player1:
            return draft.player1InitialPx != nil
        case .player2:
            return draft.player2InitialPx != nil
        }
    }
}

private struct VideoCalibrationCanvas: View {
    var player: AVPlayer
    var videoSize: CGSize
    var draft: CalibrationDraft
    var activeStep: CalibrationCaptureStep
    var onTap: (CourtPoint) -> Void

    var body: some View {
        GeometryReader { proxy in
            let videoRect = fittedRect(for: videoSize, in: proxy.size)

            ZStack {
                Color.black

                VideoPlayer(player: player)
                    .frame(width: videoRect.width, height: videoRect.height)
                    .position(x: videoRect.midX, y: videoRect.midY)
                    .allowsHitTesting(false)

                Rectangle()
                    .stroke(.white.opacity(0.55), lineWidth: 1)
                    .frame(width: videoRect.width, height: videoRect.height)
                    .position(x: videoRect.midX, y: videoRect.midY)

                ForEach(CalibrationLandmark.allCases) { landmark in
                    if let point = draft.point(for: landmark) {
                        CalibrationPointMarker(
                            label: "\(markerIndex(for: landmark))",
                            tint: activeStep == .landmark(landmark) ? RallyIQTheme.ballYellow : RallyIQTheme.courtBlue
                        )
                        .position(viewPoint(for: point, in: videoRect))
                    }
                }

                if let point = draft.player1InitialPx {
                    CalibrationPointMarker(label: "P1", tint: RallyIQTheme.courtGreen)
                        .position(viewPoint(for: point, in: videoRect))
                }

                if let point = draft.player2InitialPx {
                    CalibrationPointMarker(label: "P2", tint: RallyIQTheme.tinRed)
                        .position(viewPoint(for: point, in: videoRect))
                }

                VStack {
                    HStack {
                        Text(activeStep.title)
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(.thinMaterial, in: Capsule())
                        Spacer()
                    }
                    Spacer()
                }
                .padding(10)
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onEnded { value in
                        guard videoRect.contains(value.location) else {
                            return
                        }
                        onTap(pixelPoint(for: value.location, in: videoRect))
                    }
            )
        }
        .aspectRatio(videoSize.width / max(videoSize.height, 1), contentMode: .fit)
    }

    private func markerIndex(for landmark: CalibrationLandmark) -> Int {
        (CalibrationLandmark.allCases.firstIndex(of: landmark) ?? 0) + 1
    }

    private func fittedRect(for sourceSize: CGSize, in containerSize: CGSize) -> CGRect {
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

    private func viewPoint(for point: CourtPoint, in videoRect: CGRect) -> CGPoint {
        CGPoint(
            x: videoRect.minX + CGFloat(point.x / Double(videoSize.width)) * videoRect.width,
            y: videoRect.minY + CGFloat(point.y / Double(videoSize.height)) * videoRect.height
        )
    }

    private func pixelPoint(for location: CGPoint, in videoRect: CGRect) -> CourtPoint {
        CourtPoint(
            x: Double((location.x - videoRect.minX) / videoRect.width) * Double(videoSize.width),
            y: Double((location.y - videoRect.minY) / videoRect.height) * Double(videoSize.height)
        )
    }
}

private struct CalibrationPointMarker: View {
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

private struct LandmarkStatusRow: View {
    var landmark: CalibrationLandmark
    var index: Int
    var point: CourtPoint?
    var isActive: Bool

    var body: some View {
        HStack(spacing: 12) {
            Text(index.formatted())
                .font(.caption.weight(.bold))
                .foregroundStyle(RallyIQTheme.onAccent)
                .frame(width: 24, height: 24)
                .background(isActive ? RallyIQTheme.ballYellow : RallyIQTheme.courtBlue, in: Circle())

            Text(landmark.displayName)
                .foregroundStyle(RallyIQTheme.primaryText)

            Spacer()

            if let point {
                Text("\(Int(point.x)), \(Int(point.y))")
                    .font(.caption)
                    .foregroundStyle(RallyIQTheme.secondaryText)
            } else {
                Image(systemName: "minus.circle")
                    .foregroundStyle(RallyIQTheme.tertiaryText)
            }
        }
    }
}

private struct PlayerPointRow: View {
    var title: String
    var point: CourtPoint?
    var isActive: Bool

    var body: some View {
        HStack {
            Image(systemName: isActive ? "largecircle.fill.circle" : "circle")
                .foregroundStyle(isActive ? RallyIQTheme.accent : RallyIQTheme.tertiaryText)
            Text(title)
                .foregroundStyle(RallyIQTheme.primaryText)
            Spacer()
            if let point {
                Text("\(Int(point.x)), \(Int(point.y))")
                    .font(.caption)
                    .foregroundStyle(RallyIQTheme.secondaryText)
            } else {
                Image(systemName: "minus.circle")
                    .foregroundStyle(RallyIQTheme.tertiaryText)
            }
        }
    }
}

#Preview {
    NavigationStack {
        CalibrationView(
            session: RallySession(
                id: UUID(),
                originalFilename: "practice.mov",
                videoRelativePath: "Videos/practice.mov",
                createdAt: .now,
                updatedAt: .now,
                status: .needsCalibration,
                durationSeconds: nil
            ),
            videoURL: URL(fileURLWithPath: "/tmp/practice.mov"),
            onSave: { _ in }
        )
    }
}
