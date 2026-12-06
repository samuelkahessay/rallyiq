import CoreVideo
import XCTest
@testable import RallyIQ

final class FrameDistributorTests: XCTestCase {
    private func frame(time: TimeInterval) -> CameraFrame {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 1, 1, kCVPixelFormatType_32BGRA, nil, &buffer)
        return CameraFrame(pixelBuffer: buffer!, time: time, orientation: .up)
    }

    func testDeliversLatestFrameAndDropsStale() async {
        let distributor = FrameDistributor()
        let gate = XCTestExpectation(description: "first frame entered consumer")
        let release = XCTestExpectation(description: "released")
        let received = Received()
        _ = distributor.makeTap(label: "t", minimumInterval: 0) { frame in
            await received.append(frame.time)
            if await received.count == 1 {
                gate.fulfill()
                _ = await XCTWaiter.fulfillment(of: [release], timeout: 2)
            }
        }
        distributor.distribute(frame(time: 0))
        await fulfillment(of: [gate], timeout: 2)
        // While the consumer is busy, three more frames arrive; only the newest survives.
        distributor.distribute(frame(time: 1))
        distributor.distribute(frame(time: 2))
        distributor.distribute(frame(time: 3))
        release.fulfill()
        try? await Task.sleep(nanoseconds: 200_000_000)
        let times = await received.values
        XCTAssertEqual(times, [0, 3])
        distributor.invalidateAll()
    }

    func testMinimumIntervalDropsCloseFramesButAcceptsTimeReset() async {
        let distributor = FrameDistributor()
        let received = Received()
        _ = distributor.makeTap(label: "t", minimumInterval: 0.18) { frame in
            await received.append(frame.time)
        }
        for time in [0.0, 0.05, 0.1, 0.2] { // 0.05/0.1 dropped by cadence, 0.2 accepted
            distributor.distribute(frame(time: time))
            try? await Task.sleep(nanoseconds: 60_000_000)
        }
        distributor.distribute(frame(time: 0.0)) // new session time base: must not stall
        try? await Task.sleep(nanoseconds: 120_000_000)
        let times = await received.values
        XCTAssertEqual(times, [0.0, 0.2, 0.0])
        distributor.invalidateAll()
    }

    func testStatsCountStaleDropsAndLatency() async {
        let distributor = FrameDistributor()
        let gate = XCTestExpectation(description: "first frame entered consumer")
        let release = XCTestExpectation(description: "released")
        let received = Received()
        let tap = distributor.makeTap(label: "t", minimumInterval: 0) { frame in
            await received.append(frame.time)
            if await received.count == 1 {
                gate.fulfill()
                _ = await XCTWaiter.fulfillment(of: [release], timeout: 2)
            }
        }
        distributor.distribute(frame(time: 0))
        await fulfillment(of: [gate], timeout: 2)
        // Times 1 and 2 are superseded by 3 while the consumer is busy: two stale drops.
        distributor.distribute(frame(time: 1))
        distributor.distribute(frame(time: 2))
        distributor.distribute(frame(time: 3))
        release.fulfill()
        try? await Task.sleep(nanoseconds: 200_000_000)
        let stats = tap.stats()
        XCTAssertEqual(stats.offered, 4)
        XCTAssertEqual(stats.consumed, 2)
        XCTAssertEqual(stats.staleDropped, 2)
        XCTAssertEqual(stats.cadenceDropped, 0)
        XCTAssertEqual(stats.droppedFrames, 2)
        // Consumed frame.time span 0->3 across 2 frames => 1 interval over 3s.
        XCTAssertEqual(stats.effectiveFPS, 1.0 / 3.0, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(stats.lastLatencySeconds, 0)
        distributor.invalidateAll()
    }

    func testStatsCountCadenceDrops() async {
        let distributor = FrameDistributor()
        let received = Received()
        let tap = distributor.makeTap(label: "t", minimumInterval: 0.18) { frame in
            await received.append(frame.time)
        }
        for time in [0.0, 0.05, 0.1, 0.2] { // 0.05/0.1 dropped by cadence
            distributor.distribute(frame(time: time))
            try? await Task.sleep(nanoseconds: 60_000_000)
        }
        try? await Task.sleep(nanoseconds: 60_000_000)
        let stats = tap.stats()
        XCTAssertEqual(stats.offered, 4)
        XCTAssertEqual(stats.consumed, 2)
        XCTAssertEqual(stats.cadenceDropped, 2)
        XCTAssertEqual(stats.staleDropped, 0)
        XCTAssertEqual(stats.droppedFrames, 2)
        distributor.invalidateAll()
    }

    func testInvalidateStopsDelivery() async {
        let distributor = FrameDistributor()
        let received = Received()
        let tap = distributor.makeTap(label: "t", minimumInterval: 0) { frame in
            await received.append(frame.time)
        }
        tap.invalidate()
        distributor.distribute(frame(time: 1))
        try? await Task.sleep(nanoseconds: 120_000_000)
        let count = await received.count
        XCTAssertEqual(count, 0)
    }
}

private actor Received {
    private(set) var values: [TimeInterval] = []
    var count: Int { values.count }
    func append(_ value: TimeInterval) { values.append(value) }
}
