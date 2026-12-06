import AVFoundation
import SwiftUI

/// Swing Studio's full-screen experience: an orientation-agnostic flow through setup → live →
/// summary, sharing one camera preview with the live skeleton overlay on top. Works in
/// portrait or landscape; capture orientation is chosen during setup and locked once practice
/// starts so the recording and replay stay consistent.
///
/// Hosted directly as a tab. `onFinish` runs after the summary is saved or discarded; the host
/// uses it to start a fresh session.
struct SwingStudioView: View {
    @State private var model: SwingStudioViewModel
    private let onFinish: () -> Void

    init(store: SwingStudioStore = SwingStudioStore(), onFinish: @escaping () -> Void) {
        _model = State(initialValue: SwingStudioViewModel(store: store))
        self.onFinish = onFinish
    }

    var body: some View {
        GeometryReader { proxy in
            stageContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .onChange(of: proxy.size) { _, _ in syncCaptureOrientation() }
        }
        // Respect the safe area for controls; the camera preview bleeds full-screen on its own
        // (see `cameraLayer`). A full-bleed black backdrop keeps the Dynamic Island region dark.
        .background(Color.black.ignoresSafeArea())
        .task {
            syncCaptureOrientation()
            await model.onAppear()
        }
        .onDisappear { model.onDisappear() }
        .statusBarHidden(true)
        // Once practice starts the camera and recording own the screen, so the tab bar steps
        // aside until the summary is saved or discarded.
        .toolbarVisibility(model.stage == .setup ? .automatic : .hidden, for: .tabBar)
    }

    /// Matches capture orientation to the interface while still in setup; once practice
    /// starts the orientation is locked for the session.
    private func syncCaptureOrientation() {
        guard model.stage == .setup else { return }
        model.camera.setInterfaceOrientation(currentInterfaceOrientation())
    }

    private func currentInterfaceOrientation() -> UIInterfaceOrientation {
        UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first?.interfaceOrientation ?? .portrait
    }

    @ViewBuilder private var stageContent: some View {
        if model.stage == .summary {
            summaryStage
        } else {
            // Setup and live share ONE camera preview. Keeping `cameraLayer` mounted across the
            // setup→live transition stops SwiftUI from tearing down and recreating the
            // AVCaptureVideoPreviewLayer — which flashed the preview black at the moment recording
            // started. Only the overlay controls swap between the two stages.
            ZStack {
                cameraLayer
                if model.stage == .setup {
                    setupOverlay
                } else {
                    liveOverlay
                }
            }
        }
    }

    // MARK: - Shared camera layer

    private var cameraLayer: some View {
        ZStack {
            if model.camera.canUseCamera {
                SwingCameraPreview(
                    session: model.camera.session,
                    rotationAngle: model.camera.rotationAngle,
                    isMirrored: model.camera.isPreviewMirrored
                )
                SwingSkeletonOverlayView(
                    pose: model.latestPose,
                    trail: model.wristTrail,
                    sourceSize: model.sourceSize,
                    handedness: model.handedness,
                    phase: model.currentPhase,
                    focusJoint: focusJoint,
                    focusJointColor: coachingColor,
                    mirrored: model.camera.isPreviewMirrored
                )
            } else {
                cameraUnavailable
            }
        }
        // Preview + skeleton fill the whole screen as one unit (they share a coordinate space for
        // the `.resizeAspect` overlay fitting). Controls stay inset by respecting the safe area.
        .ignoresSafeArea()
    }

    private var cameraUnavailable: some View {
        VStack(spacing: 12) {
            Image(systemName: "video.slash")
                .font(.system(size: 44))
            Text(model.camera.statusMessage ?? "Preparing camera…")
                .font(.headline)
                .multilineTextAlignment(.center)
        }
        .foregroundStyle(.white)
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Setup stage

    private var setupOverlay: some View {
        VStack {
            HStack(alignment: .top) {
                pitchChip
                Spacer()
                if model.camera.canFlipCamera { flipCameraButton }
            }
            Spacer()
            setupControls
        }
        .padding(20)
    }

    private var setupControls: some View {
        VStack(spacing: 14) {
            bodyVisibilityHint
            Picker("Racquet hand", selection: $model.handedness) {
                Text("Right-handed").tag(PlayerHandedness.right)
                Text("Left-handed").tag(PlayerHandedness.left)
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 360)

            Button {
                Task { await model.startPractice() }
            } label: {
                Label("Start practice", systemImage: "figure.tennis")
                    .font(.headline)
                    .frame(maxWidth: 360)
                    .padding(.vertical, 14)
            }
            .buttonStyle(.borderedProminent)
            .tint(.green)
            // Never block recording on body detection — people filming themselves tap record first,
            // then back up into frame. Body visibility is surfaced as a hint, not a gate.
            .disabled(!model.camera.canUseCamera)
        }
        .padding(18)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }

    private var bodyVisibilityHint: some View {
        Label(
            model.bodyVisible ? "Full body in frame — ready" : "Tip: step back so your whole body is in frame",
            systemImage: model.bodyVisible ? "checkmark.circle.fill" : "figure.stand"
        )
        .font(.subheadline.weight(.medium))
        .foregroundStyle(model.bodyVisible ? .green : .white)
    }

    // MARK: - Live stage

    private var liveOverlay: some View {
        VStack {
            HStack(alignment: .top, spacing: 12) {
                recordingIndicator
                phaseTracker
                if model.isThermallyStressed { thermalIndicator }
                Spacer()
                swingCountIndicator
                endButton
            }
            Spacer()
            coachingCueOverlay
        }
        .padding(20)
    }

    /// REC as a bare pulsing dot — the universal recording symbol, legible from across a court
    /// where the old "REC" caption was not.
    private var recordingIndicator: some View {
        Image(systemName: "record.circle.fill")
            .font(.system(size: 26))
            .foregroundStyle(.red)
            .symbolEffect(.pulse)
            .padding(7)
            .background(.thinMaterial, in: Circle())
            .accessibilityLabel("Recording")
    }

    /// Swing phase as a five-dot tracker (idle → prep → downswing → contact → follow-through),
    /// the current dot enlarged and in the same colour used on the skeleton joints.
    private var phaseTracker: some View {
        HStack(spacing: 6) {
            ForEach(SwingPhase.allCases, id: \.self) { phase in
                let isCurrent = phase == model.currentPhase
                Circle()
                    .fill(isCurrent ? phase.overlayColor : Color.white.opacity(0.3))
                    .frame(width: isCurrent ? 15 : 8, height: isCurrent ? 15 : 8)
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background(.thinMaterial, in: Capsule())
        .animation(.easeInOut(duration: 0.2), value: model.currentPhase)
        .accessibilityLabel("Swing phase: \(model.currentPhase.rawValue)")
    }

    private var thermalIndicator: some View {
        Image(systemName: "thermometer.snowflake")
            .font(.system(size: 22, weight: .semibold))
            .foregroundStyle(.orange)
            .padding(8)
            .background(.thinMaterial, in: Circle())
            .accessibilityLabel("Cooling — device warm")
    }

    private var swingCountIndicator: some View {
        HStack(spacing: 5) {
            Image(systemName: "figure.tennis")
                .font(.system(size: 15, weight: .semibold))
            Text("\(model.swings.count)")
                .font(.system(size: 30, weight: .heavy, design: .rounded))
                .contentTransition(.numericText())
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(.thinMaterial, in: Capsule())
        .animation(.snappy, value: model.swings.count)
        .accessibilityLabel("\(model.swings.count) swings")
    }

    /// The coaching cue as a big directional symbol + one-word label (the sentence is spoken
    /// aloud). Falls back to the spoken text for a cue whose focus area doesn't map to a symbol.
    @ViewBuilder
    private var coachingCueOverlay: some View {
        if model.bodyVisible, let symbol = coachingSymbol {
            VStack(spacing: 4) {
                Image(systemName: symbol.systemImage)
                    .font(.system(size: 58, weight: .heavy))
                    .symbolEffect(.pulse)
                Text(symbol.label)
                    .font(.system(size: 24, weight: .heavy, design: .rounded))
            }
            .foregroundStyle(coachingColor)
            .shadow(color: .black.opacity(0.55), radius: 4, y: 1)
            .padding(.horizontal, 26).padding(.vertical, 14)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
            .padding(.bottom, 14)
            .accessibilityLabel("Coaching: \(model.lastCue ?? symbol.label)")
        } else if model.bodyVisible, let cue = lastCueText {
            Text(cue)
                .font(.headline)
                .foregroundStyle(.white)
                .padding(.horizontal, 16).padding(.vertical, 10)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(.bottom, 12)
        }
    }

    private var coachingSymbol: CoachingCueSymbol? {
        CoachingCueSymbolMap.symbol(
            forFocusArea: model.lastCueFocusArea,
            isReinforcing: model.lastCueIsReinforcing ?? false,
            handedness: model.handedness,
            isPreviewMirrored: model.camera.isPreviewMirrored
        )
    }

    /// Green when the cue praises good form, yellow when it corrects — used for both the HUD
    /// symbol and the skeleton joint ring so they always agree.
    private var coachingColor: Color {
        coachingSymbol?.tone == .reinforce ? .green : .yellow
    }

    /// Which skeleton joint the active cue's arrow points at, resolved for the player's racquet
    /// side — passed to the overlay so it can ring that joint.
    private var focusJoint: SwingBodyJoint? {
        switch coachingSymbol?.region {
        case .wrist: return model.handedness.racquetWrist
        case .shoulder: return model.handedness.racquetShoulder
        case .root: return .root
        case nil: return nil
        }
    }

    private var endButton: some View {
        Button(role: .destructive) {
            Task { await model.endPractice() }
        } label: {
            Label("End", systemImage: "stop.fill")
                .font(.subheadline.weight(.bold))
                .padding(.horizontal, 14).padding(.vertical, 7)
        }
        .buttonStyle(.borderedProminent)
        .tint(.red)
    }

    private var lastCueText: String? { model.lastCue }

    // MARK: - Summary stage

    private var summaryStage: some View {
        SwingStudioSummaryView(
            swings: model.swings,
            videoURL: model.recordingURL,
            duration: model.sessionDuration,
            mount: model.pitchReading.mount,
            handedness: model.handedness,
            summaryText: model.summaryText,
            sourceSize: model.sourceSize,
            onSave: {
                model.saveSession()
                onFinish()
            },
            onDiscard: {
                model.discardSession()
                onFinish()
            }
        )
    }

    // MARK: - Chips & gate

    private var pitchChip: some View {
        Label(
            "\(model.pitchReading.mount.displayName) · \(Int(model.pitchReading.pitchDegrees.rounded()))°",
            systemImage: mountIcon
        )
        .font(.subheadline.weight(.semibold))
        .foregroundStyle(.white)
        .padding(.horizontal, 12).padding(.vertical, 7)
        .background(.thinMaterial, in: Capsule())
    }

    private var mountIcon: String {
        switch model.pitchReading.mount {
        case .angledUp: return "arrow.up.right.circle"
        case .level: return "minus.circle"
        case .angledDown: return "arrow.down.right.circle"
        }
    }

    /// Toggles between the back and front cameras. Setup-only — the camera and orientation lock
    /// once practice starts so the recording stays consistent.
    private var flipCameraButton: some View {
        Button {
            model.flipCamera()
        } label: {
            Image(systemName: "arrow.triangle.2.circlepath.camera")
                .font(.headline)
                .foregroundStyle(.white)
                .padding(10)
                .background(.thinMaterial, in: Circle())
        }
        .accessibilityLabel("Flip camera")
    }
}

/// Entry-point card for the Train tab. Launches Swing Studio and surfaces how many practice
/// sessions are already saved on device.
struct SwingStudioCard: View {
    var savedCount: Int

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: "figure.tennis")
                .font(.system(size: 26, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 52, height: 52)
                .background(Circle().fill(.white.opacity(0.18)))

            VStack(alignment: .leading, spacing: 3) {
                Text("Swing Studio")
                    .font(.headline)
                    .foregroundStyle(.white)
                Text("Live on-device swing analysis")
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.9))
                if savedCount > 0 {
                    Text("\(savedCount) saved session\(savedCount == 1 ? "" : "s")")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.75))
                }
            }
            Spacer()
            Image(systemName: "chevron.right")
                .font(.headline)
                .foregroundStyle(.white.opacity(0.85))
        }
        .padding(16)
        .background(
            LinearGradient(colors: [.green, .teal], startPoint: .topLeading, endPoint: .bottomTrailing),
            in: RoundedRectangle(cornerRadius: 20, style: .continuous)
        )
        .overlay(alignment: .topTrailing) {
            Text("NEW")
                .font(.caption2.bold())
                .foregroundStyle(.white)
                .padding(.horizontal, 8).padding(.vertical, 3)
                .background(.white.opacity(0.25), in: Capsule())
                .padding(10)
        }
    }
}

/// Hosts the capture preview using `AVCaptureVideoPreviewLayer` at `.resizeAspect`, matching
/// the aspect-fit mapping the skeleton overlay assumes. The preview layer owns its own
/// connection — separate from the data-output connection that `LiveCamera` rotates —
/// so it gets the same `rotationAngle`. Left at its default it would be pillarboxed into a
/// strip that no longer lines up with the overlay.
private struct SwingCameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    var rotationAngle: CGFloat
    var isMirrored: Bool

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.configure(session: session, rotationAngle: rotationAngle, isMirrored: isMirrored)
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {
        uiView.configure(session: session, rotationAngle: rotationAngle, isMirrored: isMirrored)
    }

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        private var rotationAngle: CGFloat = 0
        private var isMirrored = false

        func configure(session: AVCaptureSession, rotationAngle: CGFloat, isMirrored: Bool) {
            self.rotationAngle = rotationAngle
            self.isMirrored = isMirrored
            previewLayer.session = session
            previewLayer.videoGravity = .resizeAspect
            applyConnectionSettings()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            applyConnectionSettings()
        }

        /// Rotates and (for the front lens) mirrors the preview-layer connection. The mirror is
        /// applied only here, so the data output, recording, and Vision frames stay un-mirrored.
        /// The connection can be nil until the layer joins the hierarchy, so this also runs from
        /// `layoutSubviews`.
        private func applyConnectionSettings() {
            guard let connection = previewLayer.connection else { return }
            if connection.isVideoRotationAngleSupported(rotationAngle) {
                connection.videoRotationAngle = rotationAngle
            }
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = isMirrored
            }
        }
    }
}
