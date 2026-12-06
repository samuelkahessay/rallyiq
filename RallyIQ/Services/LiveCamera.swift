@preconcurrency import AVFoundation
import CoreVideo
import Foundation
import Observation
import UIKit

/// Pure mapping from interface orientation to the capture rotation that yields an upright
/// image from the back camera, plus the resulting on-screen frame size. Kept free of
/// AVFoundation side effects so it stays unit-testable.
enum CaptureGeometry {
    /// `videoRotationAngle` (degrees clockwise) that makes the camera upright for the given
    /// interface orientation. 0° = landscape-right (the originally shipped back-camera value).
    /// The front lens faces the opposite direction; on the devices we target the same angles
    /// produce an upright image, so the front column mirrors the back today.
    static func rotationAngle(
        for orientation: UIInterfaceOrientation,
        position: AVCaptureDevice.Position = .back
    ) -> CGFloat {
        let base: CGFloat
        switch orientation {
        case .landscapeRight: base = 0
        case .portrait: base = 90
        case .landscapeLeft: base = 180
        case .portraitUpsideDown: base = 270
        default: base = 90
        }
        // Single orientation knob for the front lens: if a real device shows the front preview
        // rotated, set `frontOffset = 180` and the front column shifts accordingly.
        let frontOffset: CGFloat = 0
        guard position == .front else { return base }
        return (base + frontOffset).truncatingRemainder(dividingBy: 360)
    }

    /// On-screen frame size after applying `rotationAngle` to a native-landscape sensor
    /// buffer of `sensorSize`. Portrait angles (90/270) swap width and height.
    static func displaySize(sensorSize: CGSize, rotationAngle: CGFloat) -> CGSize {
        let normalized = ((Int(rotationAngle.rounded()) % 360) + 360) % 360
        if normalized == 90 || normalized == 270 {
            return CGSize(width: sensorSize.height, height: sensorSize.width)
        }
        return sensorSize
    }

    /// Whether a video track renders taller than wide once its preferred transform is
    /// applied (iPhone portrait recordings are landscape buffers + a 90° transform).
    static func isPortrait(naturalSize: CGSize, preferredTransform: CGAffineTransform) -> Bool {
        let transformed = naturalSize.applying(preferredTransform)
        return abs(transformed.height) > abs(transformed.width)
    }

    /// Display aspect ratio (width ÷ height) of a video track once its preferred transform is
    /// applied, so a player can be sized to the actual footage instead of a hardcoded 16:9.
    /// Falls back to 16:9 when the track has no usable dimensions.
    static func displayAspectRatio(
        naturalSize: CGSize,
        preferredTransform: CGAffineTransform
    ) -> CGFloat {
        let transformed = naturalSize.applying(preferredTransform)
        let width = abs(transformed.width)
        let height = abs(transformed.height)
        guard width > 0, height > 0 else { return 16.0 / 9.0 }
        return width / height
    }
}

/// A physical back-camera lens. `.wide` is the standard 1x camera; `.ultraWide` is the 0.5x
/// camera present on dual/triple-camera iPhones. The front camera is always treated as `.wide`.
enum CameraLens: Sendable, Equatable {
    case wide
    case ultraWide
}

/// Pure lens-selection policy, kept free of AVFoundation *session* side effects so it stays
/// unit-testable (mirrors `CaptureGeometry`). Given the requested lens and what the hardware
/// offers, it decides which lens actually gets attached and whether to turn on geometric
/// distortion correction. `LiveCamera` just executes the returned decision.
enum LensSelection {
    struct Decision: Sendable, Equatable {
        /// The lens that will actually be attached — may differ from the request on a fallback.
        var lens: CameraLens
        /// True when an ultra-wide request fell back to the wide lens (no ultra-wide hardware).
        var didFallBackToWide: Bool
        /// Whether to enable geometric distortion correction on the attached device.
        var enablesDistortionCorrection: Bool
    }

    /// - Parameters:
    ///   - desired: the lens the caller wants.
    ///   - ultraWideAvailable: whether a back ultra-wide device exists on this hardware.
    ///   - distortionCorrectionSupported: whether the ultra-wide device supports geometric
    ///     distortion correction (only consulted when ultra-wide is chosen).
    static func resolve(
        desired: CameraLens,
        ultraWideAvailable: Bool,
        distortionCorrectionSupported: Bool
    ) -> Decision {
        let useUltraWide = desired == .ultraWide && ultraWideAvailable
        let lens: CameraLens = useUltraWide ? .ultraWide : .wide
        let didFallBack = desired == .ultraWide && !ultraWideAvailable
        // Correction only matters for the ultra-wide lens (heavy barrel distortion). The wide
        // lens is effectively rectilinear and is what the court keypoint model was tuned on, so leave GDC off
        // there to preserve its field of view unchanged.
        let enablesCorrection = lens == .ultraWide && distortionCorrectionSupported
        return Decision(
            lens: lens,
            didFallBackToWide: didFallBack,
            enablesDistortionCorrection: enablesCorrection
        )
    }
}

/// The one live capture camera, shared by every lens. A single `AVCaptureSession` that
/// feeds the latest frame to analysis through the `FrameDistributor` and records per the
/// lens's `CaptureProfile`: the swing lens writes every frame itself (video-only,
/// pose-aligned timestamps), the court lens records via movie-file output **with audio**
/// so the saved session keeps its soundtrack.
@MainActor
@Observable
final class LiveCamera {
    let session = AVCaptureSession()
    /// Frame fan-out for analysis consumers. Lenses attach taps; the capture delegate
    /// distributes every delivered frame.
    let distributor = FrameDistributor()

    private(set) var status: CameraStatus = .idle
    private(set) var isRecording = false
    /// Whether the live preview is intentionally halted (court review flow) while the
    /// configuration stays intact.
    private(set) var isPreviewFrozen = false

    /// Which physical camera is active. Defaults to the back lens; `flipCamera()` toggles it
    /// when the profile allows.
    private(set) var cameraPosition: AVCaptureDevice.Position = .back

    /// Which back lens is active (0.5x ultra-wide vs 1x wide). Seeded from the profile at
    /// configure time; `setUltraWide(_:)` switches it during setup. The front camera is always
    /// wide, so this only tracks the back-lens choice.
    private(set) var currentLens: CameraLens = .wide

    /// Whether an ultra-wide (0.5x) back lens can be toggled: the profile must allow it and the
    /// hardware must actually have one. Resolved once at configure time. Gates the 0.5x/1x UI.
    private(set) var canToggleLens = false

    /// Convenience for the UI: whether the 0.5x ultra-wide lens is currently active.
    var isUltraWide: Bool { currentLens == .ultraWide }

    /// Optical-axis facing used by the pitch monitor — the front lens inverts the rear pitch.
    var facing: CameraFacing { cameraPosition == .front ? .front : .back }

    /// The front preview is mirrored so a player facing the screen self-corrects as in a
    /// mirror. Only the *preview* is mirrored; the recording and Vision frames stay un-mirrored
    /// (see `applyMirroring`), so handedness and the saved video keep a true left/right.
    var isPreviewMirrored: Bool { cameraPosition == .front }

    /// Whether a front wide-angle camera exists to flip to (gates the flip control).
    var canFlipCamera: Bool {
        profile.allowsCameraFlip
            && AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) != nil
    }

    /// Native sensor frame size (always landscape). The on-screen `videoSize` is derived
    /// from this and the current rotation.
    private var sensorSize = CGSize(width: 1920, height: 1080)
    /// Capture rotation applied to the preview, the analysis frames, and the recording.
    /// 0° = landscape-right. Follows the interface via `setInterfaceOrientation`, which
    /// freezes it while recording.
    private(set) var rotationAngle: CGFloat = 0
    /// Last interface orientation handed in, retained so `flipCamera()` can recompute the
    /// rotation for the new lens.
    private var interfaceOrientation: UIInterfaceOrientation = .portrait

    /// On-screen frame size after rotation — portrait swaps the sensor's width and height.
    /// Overlays and replay project against this.
    var videoSize: CGSize {
        CaptureGeometry.displaySize(sensorSize: sensorSize, rotationAngle: rotationAngle)
    }

    private let profile: CaptureProfile
    private let videoOutput = AVCaptureVideoDataOutput()
    private var movieOutput: AVCaptureMovieFileOutput?
    private let movieRecordingDelegate = MovieRecordingDelegate()
    private let sampleQueue = DispatchQueue(label: "dev.skahessay.rallyiq.live-camera-capture")
    private let sampleDelegate: CaptureFrameDelegate
    private let sessionQueue = DispatchQueue(label: "dev.skahessay.rallyiq.live-camera-session")
    private var isConfigured = false
    /// True from a movie-mode `beginRecording()` until `finishRecording()` consumes it;
    /// guards `finishRecording()` from returning a stale URL when no movie recording is
    /// in flight.
    private var hasPendingMovieRecording = false

    init(profile: CaptureProfile) {
        self.profile = profile
        self.sampleDelegate = CaptureFrameDelegate(distributor: distributor)
    }

    var canUseCamera: Bool { status == .ready }

    var statusMessage: String? {
        switch status {
        case .idle, .requestingAccess, .ready: return nil
        case .denied:
            return profile.needsMicrophone
                ? "Camera and microphone access are required."
                : "Camera access is required for Swing Studio."
        case .unavailable: return "The camera is unavailable on this device."
        case .failed(let message): return message
        }
    }

    func requestAccessAndConfigure() async {
        if isConfigured {
            startSession()
            return
        }
        status = .requestingAccess
        let cameraGranted = await AVCaptureDevice.requestAccess(for: .video)
        let microphoneGranted = profile.needsMicrophone
            ? await AVCaptureDevice.requestAccess(for: .audio)
            : true
        guard cameraGranted, microphoneGranted else {
            status = .denied
            return
        }
        configureSession()
    }

    func startSession() {
        guard canUseCamera else { return }
        sessionQueue.async { [session] in
            if !session.isRunning { session.startRunning() }
        }
    }

    func stopSession() {
        if let movieOutput, movieOutput.isRecording {
            movieOutput.stopRecording()
            isRecording = false
        }
        isPreviewFrozen = false
        sessionQueue.async { [session] in
            if session.isRunning { session.stopRunning() }
        }
    }

    /// Halts the live preview while keeping the configured session (court review flow).
    func freezePreview() {
        guard canUseCamera else { return }
        isPreviewFrozen = true
        sessionQueue.async { [session] in
            if session.isRunning { session.stopRunning() }
        }
    }

    func resumePreview() {
        guard canUseCamera else { return }
        isPreviewFrozen = false
        startSession()
    }

    /// Begins recording to a fresh temporary file per the profile's recording mode.
    /// Returns the URL the finished recording will land at, or nil when recording could
    /// not start (movie output missing or already recording).
    @discardableResult
    func beginRecording() -> URL? {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).mov")
        switch profile.recording {
        case .frameWriter:
            sampleDelegate.setWriter(SwingSessionRecordingWriter(outputURL: url))
        case .movieFile:
            guard let movieOutput, !movieOutput.isRecording else { return nil }
            movieRecordingDelegate.prepare()
            hasPendingMovieRecording = true
            movieOutput.startRecording(to: url, recordingDelegate: movieRecordingDelegate)
        }
        isRecording = true
        return url
    }

    /// Finalizes the current recording and returns the written file URL. In movie mode
    /// this stops the in-flight movie output (if still running) and returns its URL, or
    /// nil when no movie recording is pending.
    func finishRecording() async throws -> URL? {
        defer { isRecording = false }
        switch profile.recording {
        case .frameWriter:
            guard let writer = sampleDelegate.takeWriter() else { return nil }
            return try await writer.finish()
        case .movieFile:
            guard hasPendingMovieRecording else { return nil }
            hasPendingMovieRecording = false
            if let movieOutput, movieOutput.isRecording {
                movieOutput.stopRecording()
            }
            return try await movieRecordingDelegate.finishedURL()
        }
    }

    // MARK: - Configuration

    private enum CameraConfigurationError: LocalizedError {
        case cannotAddInput
        case cannotAddOutput

        var errorDescription: String? {
            switch self {
            case .cannotAddInput: return "Camera input could not be added."
            case .cannotAddOutput: return "Camera output could not be added."
            }
        }
    }

    private func configureSession() {
        // Seed the starting lens and resolve whether the 0.5x/1x toggle is offered before the
        // first input is attached, so the initial `attachInput` opens on the profile's lens.
        currentLens = profile.prefersUltraWide ? .ultraWide : .wide
        canToggleLens = profile.allowsLensToggle && ultraWideDeviceAvailable
        session.beginConfiguration()
        do {
            guard try attachInput(position: .back) != nil else {
                status = .unavailable
                session.commitConfiguration()
                return
            }

            if profile.needsMicrophone,
               let audioDevice = AVCaptureDevice.default(for: .audio),
               let audioInput = try? AVCaptureDeviceInput(device: audioDevice),
               session.canAddInput(audioInput) {
                session.addInput(audioInput)
            }

            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            guard session.canAddOutput(videoOutput) else {
                throw CameraConfigurationError.cannotAddOutput
            }
            videoOutput.setSampleBufferDelegate(sampleDelegate, queue: sampleQueue)
            session.addOutput(videoOutput)

            if case .movieFile = profile.recording {
                let output = AVCaptureMovieFileOutput()
                guard session.canAddOutput(output) else {
                    throw CameraConfigurationError.cannotAddOutput
                }
                session.addOutput(output)
                if let connection = output.connection(with: .video),
                   connection.isVideoStabilizationSupported {
                    connection.preferredVideoStabilizationMode = .standard
                }
                movieOutput = output
            }

            applyRotationToAllConnections()
            applyMirroring(to: videoOutput.connection(with: .video))

            session.commitConfiguration()
            isConfigured = true
            status = .ready
            startSession()
        } catch {
            session.commitConfiguration()
            status = .failed(error.localizedDescription)
        }
    }

    /// Switches between the back and front wide-angle cameras. Only valid during setup —
    /// ignored while recording so a mid-session swap can't change the recording's dimensions
    /// or desync the overlay — and only when the profile allows flipping.
    func flipCamera() {
        guard profile.allowsCameraFlip, isConfigured, !isRecording else { return }
        let target: AVCaptureDevice.Position = cameraPosition == .front ? .back : .front
        session.beginConfiguration()
        do {
            guard try attachInput(position: target) != nil else {
                session.commitConfiguration()
                return
            }
            // The new input gives a fresh connection: recompute rotation for the new lens and
            // re-apply rotation + mirroring.
            rotationAngle = currentRotationAngle()
            applyRotationToAllConnections()
            applyMirroring(to: videoOutput.connection(with: .video))
            session.commitConfiguration()
        } catch {
            session.commitConfiguration()
        }
    }

    /// Whether this hardware has a back ultra-wide (0.5x) lens to select.
    private var ultraWideDeviceAvailable: Bool {
        AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back) != nil
    }

    /// Switches the back lens between 0.5x ultra-wide and 1x wide. Only valid during setup —
    /// ignored while recording so a mid-session swap can't change the recording's dimensions or
    /// desync the overlay — and only when the profile allows a lens toggle and the hardware has an
    /// ultra-wide lens. Recomputes rotation for the (possibly reframed) lens like `flipCamera()`.
    func setUltraWide(_ enabled: Bool) {
        guard canToggleLens, isConfigured, !isRecording else { return }
        let target: CameraLens = enabled ? .ultraWide : .wide
        guard target != currentLens else { return }
        session.beginConfiguration()
        currentLens = target
        do {
            guard try attachInput(position: .back) != nil else {
                session.commitConfiguration()
                return
            }
            rotationAngle = currentRotationAngle()
            applyRotationToAllConnections()
            applyMirroring(to: videoOutput.connection(with: .video))
            session.commitConfiguration()
        } catch {
            session.commitConfiguration()
        }
    }

    /// Swaps the session's sole video input to `position`, re-deriving the active format and
    /// sensor size. For the back camera the lens is chosen via `LensSelection` from `currentLens`
    /// (0.5x ultra-wide vs 1x wide); the front camera is always wide. The new input is validated
    /// before the old one is removed so a failed swap can't leave the session without a camera.
    /// Must be called inside a begin/commit pair. Returns the attached device, or nil if no
    /// camera is available.
    @discardableResult
    private func attachInput(position: AVCaptureDevice.Position) throws -> AVCaptureDevice? {
        // Only the back camera has an ultra-wide sibling; the front is always the wide lens.
        let ultraWideDevice = position == .back
            ? AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
            : nil
        let decision = LensSelection.resolve(
            desired: position == .back ? currentLens : .wide,
            ultraWideAvailable: ultraWideDevice != nil,
            distortionCorrectionSupported: ultraWideDevice?.isGeometricDistortionCorrectionSupported ?? false
        )

        let device: AVCaptureDevice
        switch decision.lens {
        case .ultraWide:
            guard let ultraWideDevice else { return nil }
            device = ultraWideDevice
        case .wide:
            guard let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
                ?? AVCaptureDevice.default(for: .video) else {
                return nil
            }
            device = wide
        }

        let input = try AVCaptureDeviceInput(device: device)
        let existing = session.inputs.compactMap { $0 as? AVCaptureDeviceInput }
            .filter { $0.device.hasMediaType(.video) }
        existing.forEach { session.removeInput($0) }
        guard session.canAddInput(input) else {
            existing.forEach { if session.canAddInput($0) { session.addInput($0) } }
            throw CameraConfigurationError.cannotAddInput
        }
        session.addInput(input)
        cameraPosition = device.position
        // Reflect any ultra-wide→wide fallback back into state so the UI shows the real lens.
        if position == .back { currentLens = decision.lens }
        session.sessionPreset = .high
        if profile.targetFormat == .hd1080p60Preferred {
            configureHighFrameRateFormat(device)
        }
        // GDC is applied after any active-format change, since setting a format resets it.
        applyDistortionCorrection(decision.enablesDistortionCorrection, to: device)
        updateSensorSize(from: device)
        return device
    }

    /// Sets hardware geometric distortion correction on `device`. Enabled for the ultra-wide
    /// lens so its barrel distortion is straightened in the ISP; the corrected buffers reach the
    /// preview, the analysis frames, and the recording alike, keeping the homography's
    /// rectilinear assumption valid. Explicitly set to `false` for the wide lens so a swap back
    /// from ultra-wide restores its native (uncorrected) field of view.
    private func applyDistortionCorrection(_ enabled: Bool, to device: AVCaptureDevice) {
        guard device.isGeometricDistortionCorrectionSupported else { return }
        guard (try? device.lockForConfiguration()) != nil else { return }
        device.isGeometricDistortionCorrectionEnabled = enabled
        device.unlockForConfiguration()
    }

    /// Selects a 1080p60 format when the device offers one so fast motion is captured
    /// smoothly; otherwise leaves the high-quality preset in place.
    private func configureHighFrameRateFormat(_ device: AVCaptureDevice) {
        let target = device.formats.first { format in
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            guard dims.width == 1920, dims.height == 1080 else { return false }
            return format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 60 }
        }
        guard let target, (try? device.lockForConfiguration()) != nil else { return }
        session.sessionPreset = .inputPriority
        device.activeFormat = target
        // Cap the *max* frame rate at 60 (min frame duration) for smooth fast motion, but leave
        // the min frame rate unpinned: pinning `activeVideoMaxFrameDuration` to 1/60 forced a
        // constant 60fps floor and blocked the system (and our thermal cadence) from throttling
        // capture down under sustained load/heat.
        device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 60)
        device.unlockForConfiguration()
    }

    /// Rotation for the interface-following orientation policy. Frozen during recording by
    /// `setInterfaceOrientation`'s `!isRecording` guard, so a mid-session rotation can't
    /// change the recording's dimensions or desync the overlay.
    private func currentRotationAngle() -> CGFloat {
        CaptureGeometry.rotationAngle(for: interfaceOrientation, position: cameraPosition)
    }

    private func applyRotationToAllConnections() {
        applyRotation(to: videoOutput.connection(with: .video))
        applyRotation(to: movieOutput?.connection(with: .video))
    }

    /// Applies the current `rotationAngle` to a capture connection, rotating the delivered
    /// buffers so the preview, analysis frames, and the recording stay upright for the
    /// active orientation.
    private func applyRotation(to connection: AVCaptureConnection?) {
        guard let connection, connection.isVideoRotationAngleSupported(rotationAngle) else { return }
        connection.videoRotationAngle = rotationAngle
    }

    /// Forces the data-output connection un-mirrored for both lenses, so the recording and the
    /// analysis frames keep a true left/right. The front *preview* is mirrored separately at the
    /// preview layer (see `isPreviewMirrored`), so handedness and the saved video stay correct.
    private func applyMirroring(to connection: AVCaptureConnection?) {
        guard let connection, connection.isVideoMirroringSupported else { return }
        connection.automaticallyAdjustsVideoMirroring = false
        connection.isVideoMirrored = false
    }

    /// Re-orients capture to match the interface. Ignored while recording so a mid-session
    /// rotation can't change the recording's dimensions or desync the overlay.
    func setInterfaceOrientation(_ orientation: UIInterfaceOrientation) {
        guard !isRecording else { return }
        interfaceOrientation = orientation
        let angle = currentRotationAngle()
        guard angle != rotationAngle else { return }
        rotationAngle = angle
        applyRotationToAllConnections()
    }

    private func updateSensorSize(from device: AVCaptureDevice) {
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        guard dims.width > 0, dims.height > 0 else { return }
        sensorSize = CGSize(width: Int(dims.width), height: Int(dims.height))
    }
}

/// Sample-buffer delegate confined to the capture queue. Records every frame when the
/// frame-writer mode is active and offers the latest to the frame distributor with a
/// recording-relative timestamp.
private final class CaptureFrameDelegate: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let distributor: FrameDistributor
    private let lock = NSLock()
    private var writer: SwingSessionRecordingWriter?
    /// Anchors the pre-recording time base at the first valid presentation timestamp,
    /// shrugging off invalid PTS values instead of poisoning frame times with NaN.
    private var frameClock = CaptureFrameClock()

    init(distributor: FrameDistributor) {
        self.distributor = distributor
    }

    func setWriter(_ writer: SwingSessionRecordingWriter) {
        lock.lock()
        self.writer = writer
        lock.unlock()
    }

    func takeWriter() -> SwingSessionRecordingWriter? {
        lock.lock()
        defer { lock.unlock() }
        let current = writer
        writer = nil
        return current
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

        lock.lock()
        let activeWriter = writer
        lock.unlock()
        if let activeWriter {
            activeWriter.appendVideoFrame(pixelBuffer: pixelBuffer, presentationTime: pts)
        }

        // Use the writer's first frame as time zero during recording so poses align with the
        // saved video; before recording, anchor via the frame clock (first valid PTS, with a
        // host-time fallback for invalid timestamps).
        let time: TimeInterval
        if let first = activeWriter?.firstVideoPresentationTime {
            let relative = CMTimeGetSeconds(pts - first)
            time = relative.isFinite ? max(0, relative) : 0
        } else {
            time = frameClock.relativeTime(for: pts, fallback: CACurrentMediaTime())
        }
        distributor.distribute(CameraFrame(pixelBuffer: pixelBuffer, time: time, orientation: .up))
    }
}

/// Bridges `AVCaptureFileOutputRecordingDelegate` to async/await for the movie-file
/// recording mode: `finishedURL()` resolves when the file finishes writing, whether the
/// await starts before or after the delegate callback lands.
private final class MovieRecordingDelegate: NSObject, AVCaptureFileOutputRecordingDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<URL?, Error>?
    private var pendingResult: Result<URL?, Error>?

    func prepare() {
        lock.lock()
        pendingResult = nil
        continuation = nil
        lock.unlock()
    }

    func finishedURL() async throws -> URL? {
        try await withCheckedThrowingContinuation { continuation in
            lock.lock()
            if let pendingResult {  // recording finished before anyone awaited
                self.pendingResult = nil
                lock.unlock()
                continuation.resume(with: pendingResult)
                return
            }
            self.continuation = continuation
            lock.unlock()
        }
    }

    func fileOutput(
        _ output: AVCaptureFileOutput,
        didFinishRecordingTo outputFileURL: URL,
        from connections: [AVCaptureConnection],
        error: Error?
    ) {
        lock.lock()
        let continuation = self.continuation
        self.continuation = nil
        let result: Result<URL?, Error> = error.map { .failure($0) } ?? .success(outputFileURL)
        if continuation == nil { pendingResult = result }
        lock.unlock()
        continuation?.resume(with: result)
    }
}
