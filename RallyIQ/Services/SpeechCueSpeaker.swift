@preconcurrency import AVFoundation
import Foundation

/// Speaks coaching cues aloud — the channel that works when the phone is behind the player
/// and the screen can't be watched. Tracks `isSpeaking` so the cue governor never talks over
/// itself, and ducks other audio while a cue plays.
@MainActor
final class SpeechCueSpeaker: NSObject {
    private(set) var isSpeaking = false

    private let synthesizer = AVSpeechSynthesizer()
    private var didConfigureAudioSession = false
    private var sessionIsActive = false

    override init() {
        super.init()
        synthesizer.delegate = self
        registerForAudioNotifications()
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    func speak(_ text: String) {
        guard !text.isEmpty else { return }
        configureAudioSessionIfNeeded()
        // Re-activate idempotently on every cue so coaching survives a prior
        // interruption (call/Siri) that silently deactivated our ducking session.
        activateSession()
        let utterance = AVSpeechUtterance(string: text)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.prefersAssistiveTechnologySettings = false
        isSpeaking = true
        synthesizer.speak(utterance)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
        isSpeaking = false
        deactivateSessionIfIdle()
    }

    // MARK: - Audio session

    private func configureAudioSessionIfNeeded() {
        guard !didConfigureAudioSession else { return }
        didConfigureAudioSession = true
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
    }

    private func activateSession() {
        guard !sessionIsActive else { return }
        try? AVAudioSession.sharedInstance().setActive(true)
        sessionIsActive = true
    }

    /// Release the ducking session once nothing is speaking so we stop suppressing
    /// the user's music/podcast the moment coaching goes quiet.
    private func deactivateSessionIfIdle() {
        guard sessionIsActive, !isSpeaking, !synthesizer.isSpeaking else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        sessionIsActive = false
    }

    // MARK: - Interruption / route-change handling

    private func registerForAudioNotifications() {
        let center = NotificationCenter.default
        center.addObserver(
            self,
            selector: #selector(handleInterruption(_:)),
            name: AVAudioSession.interruptionNotification,
            object: nil
        )
        center.addObserver(
            self,
            selector: #selector(handleRouteChange(_:)),
            name: AVAudioSession.routeChangeNotification,
            object: nil
        )
    }

    /// Pure interruption policy, unit-testable without a live AVAudioSession: a `.began`
    /// tears down our session (drop the in-flight cue so the governor doesn't wedge); a `.ended`
    /// re-arms the ducking session only when the system says `.shouldResume`. The bug this fixes
    /// was coaching going permanently silent after a call/Siri because nothing ever re-activated.
    enum AudioInterruptionResponse: Equatable { case pause, resume, stayIdle }

    nonisolated static func interruptionResponse(
        type: AVAudioSession.InterruptionType,
        shouldResume: Bool
    ) -> AudioInterruptionResponse {
        switch type {
        case .began: return .pause
        case .ended: return shouldResume ? .resume : .stayIdle
        @unknown default: return .stayIdle
        }
    }

    @objc private nonisolated func handleInterruption(_ notification: Notification) {
        guard
            let info = notification.userInfo,
            let rawType = info[AVAudioSessionInterruptionTypeKey] as? UInt,
            let type = AVAudioSession.InterruptionType(rawValue: rawType)
        else { return }
        let rawOptions = info[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
        let shouldResume = AVAudioSession.InterruptionOptions(rawValue: rawOptions).contains(.shouldResume)

        Task { @MainActor in
            switch Self.interruptionResponse(type: type, shouldResume: shouldResume) {
            case .pause:
                // The system tore down our session; drop the in-flight cue so the governor
                // isn't stuck believing we're still talking.
                self.isSpeaking = false
                self.sessionIsActive = false
            case .resume:
                // Re-arm the ducking session; the next speak() re-activates anyway, but this
                // keeps the duck ready for background/queued cues.
                self.activateSession()
            case .stayIdle:
                break
            }
        }
    }

    @objc private nonisolated func handleRouteChange(_ notification: Notification) {
        Task { @MainActor in
            // A route change (headphones unplugged, Bluetooth drop) can pause or stop
            // the synthesizer out from under us. Reconcile our flag with the real engine
            // state so the cue governor doesn't wedge.
            self.isSpeaking = self.synthesizer.isSpeaking
            if !self.isSpeaking {
                self.deactivateSessionIfIdle()
            }
        }
    }
}

extension SpeechCueSpeaker: AVSpeechSynthesizerDelegate {
    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.isSpeaking = false
            self.deactivateSessionIfIdle()
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.isSpeaking = false
            self.deactivateSessionIfIdle()
        }
    }
}
