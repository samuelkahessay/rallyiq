import XCTest
@testable import RallyIQ

final class ThermalCadenceTests: XCTestCase {
    func testStressedOnlyForSeriousAndCritical() {
        XCTAssertFalse(ThermalCadence(thermalState: .nominal).isStressed)
        XCTAssertFalse(ThermalCadence(thermalState: .fair).isStressed)
        XCTAssertTrue(ThermalCadence(thermalState: .serious).isStressed)
        XCTAssertTrue(ThermalCadence(thermalState: .critical).isStressed)
    }

    func testStrideAndIntervalPickByStress() {
        let calm = ThermalCadence(isStressed: false)
        let hot = ThermalCadence(isStressed: true)
        XCTAssertEqual(calm.stride(base: 2, stressed: 3), 2)
        XCTAssertEqual(hot.stride(base: 2, stressed: 3), 3)
        XCTAssertEqual(calm.interval(base: 0.18, stressed: 0.3), 0.18)
        XCTAssertEqual(hot.interval(base: 0.18, stressed: 0.3), 0.3)
    }

    func testTierMapsFromThermalState() {
        XCTAssertEqual(ThermalCadence(thermalState: .nominal).tier, .nominal)
        XCTAssertEqual(ThermalCadence(thermalState: .fair).tier, .fair)
        XCTAssertEqual(ThermalCadence(thermalState: .serious).tier, .stressed)
        XCTAssertEqual(ThermalCadence(thermalState: .critical).tier, .stressed)
    }

    func testThreeTierStrideAndIntervalUseMidTier() {
        let nominal = ThermalCadence(tier: .nominal)
        let fair = ThermalCadence(tier: .fair)
        let stressed = ThermalCadence(tier: .stressed)
        XCTAssertEqual(nominal.stride(base: 2, fair: 3, stressed: 4), 2)
        XCTAssertEqual(fair.stride(base: 2, fair: 3, stressed: 4), 3)
        XCTAssertEqual(stressed.stride(base: 2, fair: 3, stressed: 4), 4)
        XCTAssertEqual(nominal.interval(base: 0.18, fair: 0.24, stressed: 0.3), 0.18)
        XCTAssertEqual(fair.interval(base: 0.18, fair: 0.24, stressed: 0.3), 0.24)
        XCTAssertEqual(stressed.interval(base: 0.18, fair: 0.24, stressed: 0.3), 0.3)
    }

    func testTwoTierStrideKeepsMidTierAtBase() {
        // The mid-tier follows `base` when a call site only distinguishes hot from not.
        XCTAssertEqual(ThermalCadence(tier: .fair).stride(base: 2, stressed: 3), 2)
        XCTAssertEqual(ThermalCadence(tier: .fair).interval(base: 0.18, stressed: 0.3), 0.18)
    }

    func testMonitorCachesStateUntilNotificationPosts() {
        let box = ThermalStateBox(.nominal)
        let center = NotificationCenter()
        let monitor = ThermalStateMonitor(notificationCenter: center) { box.value }
        XCTAssertEqual(monitor.state, .nominal)

        // A change to the underlying state is NOT observed until the OS posts a change:
        // that is the whole point — no per-read system call.
        box.value = .serious
        XCTAssertEqual(monitor.state, .nominal)

        center.post(name: ProcessInfo.thermalStateDidChangeNotification, object: nil)
        XCTAssertEqual(monitor.state, .serious)
    }
}

private final class ThermalStateBox: @unchecked Sendable {
    private let lock = NSLock()
    private var _value: ProcessInfo.ThermalState
    init(_ value: ProcessInfo.ThermalState) { _value = value }
    var value: ProcessInfo.ThermalState {
        get { lock.lock(); defer { lock.unlock() }; return _value }
        set { lock.lock(); _value = newValue; lock.unlock() }
    }
}
