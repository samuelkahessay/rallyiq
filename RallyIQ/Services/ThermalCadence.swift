import Foundation

/// Caches `ProcessInfo.thermalState` and refreshes it only when the OS posts a change.
/// Reading `thermalState` is a system call; the live pipelines query the cadence once (or
/// more) per frame on the capture queue, so serving those reads from a cached value avoids
/// paying that cost every frame.
final class ThermalStateMonitor: @unchecked Sendable {
    static let shared = ThermalStateMonitor()

    private let center: NotificationCenter
    private let provider: @Sendable () -> ProcessInfo.ThermalState
    private let lock = NSLock()
    private var cachedState: ProcessInfo.ThermalState
    private var observer: NSObjectProtocol?

    init(
        notificationCenter: NotificationCenter = .default,
        provider: @escaping @Sendable () -> ProcessInfo.ThermalState = { ProcessInfo.processInfo.thermalState }
    ) {
        self.center = notificationCenter
        self.provider = provider
        self.cachedState = provider()
        self.observer = notificationCenter.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.refresh()
        }
    }

    deinit {
        if let observer { center.removeObserver(observer) }
    }

    var state: ProcessInfo.ThermalState {
        lock.lock()
        defer { lock.unlock() }
        return cachedState
    }

    private func refresh() {
        let latest = provider()
        lock.lock()
        cachedState = latest
        lock.unlock()
    }
}

/// The one home for the thermal-throttling policy the pipelines previously inlined.
/// Inference cadences widen when the device is hot so sustained live sessions degrade
/// gracefully instead of stuttering. Three coarse tiers — `nominal`, a `fair` mid-tier, and
/// `stressed` — let cadences step up before the device is fully throttled.
struct ThermalCadence: Sendable {
    enum Tier: Sendable {
        case nominal
        case fair
        case stressed
    }

    var tier: Tier

    /// Retained for the many call sites that only care whether the device is hot enough to
    /// warrant the widest cadence / a user-facing warning.
    var isStressed: Bool { tier == .stressed }

    init(thermalState: ProcessInfo.ThermalState) {
        switch thermalState {
        case .nominal: tier = .nominal
        case .fair: tier = .fair
        case .serious, .critical: tier = .stressed
        @unknown default: tier = .stressed
        }
    }

    init(isStressed: Bool) {
        tier = isStressed ? .stressed : .nominal
    }

    init(tier: Tier) {
        self.tier = tier
    }

    /// Reads the cached thermal state (see `ThermalStateMonitor`) rather than probing the OS
    /// on every access, so per-frame cadence checks stay cheap.
    static var current: ThermalCadence {
        ThermalCadence(thermalState: ThermalStateMonitor.shared.state)
    }

    /// Three-tier stride: `base` when nominal, `fair` at the mid-tier, `stressed` when hot.
    func stride(base: Int, fair: Int, stressed: Int) -> Int {
        switch tier {
        case .nominal: return base
        case .fair: return fair
        case .stressed: return stressed
        }
    }

    /// Two-tier stride: the mid-tier follows `base`.
    func stride(base: Int, stressed: Int) -> Int {
        stride(base: base, fair: base, stressed: stressed)
    }

    /// Three-tier interval: `base` when nominal, `fair` at the mid-tier, `stressed` when hot.
    func interval(base: TimeInterval, fair: TimeInterval, stressed: TimeInterval) -> TimeInterval {
        switch tier {
        case .nominal: return base
        case .fair: return fair
        case .stressed: return stressed
        }
    }

    /// Two-tier interval: the mid-tier follows `base`.
    func interval(base: TimeInterval, stressed: TimeInterval) -> TimeInterval {
        interval(base: base, fair: base, stressed: stressed)
    }
}
