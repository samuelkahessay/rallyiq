import Foundation

/// Fans camera frames out to independent consumers ("taps"), replacing both the swing
/// pipeline's detached pump task and the court pipeline's per-frame NSLock gates with
/// one back-pressure pattern: each tap keeps only the newest frame (stale frames drop),
/// consumes serially (single in-flight by construction), and enforces a minimum interval
/// between consumed frames. A slow tap never blocks its siblings or the capture queue.
final class FrameDistributor: @unchecked Sendable {
    private let lock = NSLock()
    private var taps: [FrameTap] = []

    func makeTap(
        label: String,
        minimumInterval: TimeInterval,
        consumer: @escaping @Sendable (CameraFrame) async -> Void
    ) -> FrameTap {
        let tap = FrameTap(label: label, minimumInterval: minimumInterval, consumer: consumer)
        lock.lock()
        taps.append(tap)
        lock.unlock()
        return tap
    }

    /// Called on the capture queue for every frame; never blocks.
    func distribute(_ frame: CameraFrame) {
        lock.lock()
        let current = taps
        lock.unlock()
        for tap in current { tap.offer(frame) }
    }

    func invalidateAll() {
        lock.lock()
        let current = taps
        taps.removeAll()
        lock.unlock()
        for tap in current { tap.invalidate() }
    }
}

/// A point-in-time view of a tap's throughput, for the perf HUD / logging. `droppedFrames`
/// splits into the two independent reasons a frame never reaches the consumer.
struct FrameTapStats: Sendable {
    /// Frames handed to the tap by the distributor.
    var offered: Int = 0
    /// Frames the consumer actually ran on.
    var consumed: Int = 0
    /// Frames superseded by a newer frame before the consumer picked them up (latest-wins
    /// back-pressure — the slow-consumer case).
    var staleDropped: Int = 0
    /// Frames that reached the consumer loop but were skipped to honor `minimumInterval`.
    var cadenceDropped: Int = 0
    /// Wall-clock seconds the consumer spent on the most recent frame it processed.
    var lastLatencySeconds: TimeInterval = 0
    /// Consumed frames per second, measured across the span of consumed frame timestamps.
    var effectiveFPS: Double = 0

    /// Total frames offered but never consumed, by either drop path.
    var droppedFrames: Int { staleDropped + cadenceDropped }
}

/// Thread-safe throughput counters for one tap. `offered` is bumped on the capture queue; the
/// rest on the consumer task — so all access goes through the lock. Held in a class the offer
/// path and the consumer task both capture, so neither needs to capture the tap itself.
private final class FrameTapCounters: @unchecked Sendable {
    private let lock = NSLock()
    private var offered = 0
    private var reachedLoop = 0
    private var consumed = 0
    private var cadenceDropped = 0
    private var lastLatencySeconds: TimeInterval = 0
    private var firstConsumedTime: TimeInterval?
    private var lastConsumedFrameTime: TimeInterval = 0

    func recordOffered() { lock.lock(); offered += 1; lock.unlock() }
    func recordReachedLoop() { lock.lock(); reachedLoop += 1; lock.unlock() }
    func recordCadenceDrop() { lock.lock(); cadenceDropped += 1; lock.unlock() }

    func recordConsumed(frameTime: TimeInterval, latency: TimeInterval) {
        lock.lock()
        consumed += 1
        lastLatencySeconds = latency
        if firstConsumedTime == nil { firstConsumedTime = frameTime }
        lastConsumedFrameTime = frameTime
        lock.unlock()
    }

    /// Snapshot. `staleDropped` is derived: every offered frame is either still buffered (at
    /// most one), reached the loop, or was dropped by latest-wins buffering before it got there.
    func snapshot() -> FrameTapStats {
        lock.lock()
        defer { lock.unlock() }
        var stats = FrameTapStats()
        stats.offered = offered
        stats.consumed = consumed
        stats.cadenceDropped = cadenceDropped
        stats.staleDropped = max(0, offered - reachedLoop)
        stats.lastLatencySeconds = lastLatencySeconds
        if let first = firstConsumedTime, consumed > 1 {
            let span = lastConsumedFrameTime - first
            stats.effectiveFPS = span > 0 ? Double(consumed - 1) / span : 0
        }
        return stats
    }
}

/// One consumer of the frame stream. Latest-wins buffering + a serial consumer loop give
/// single-in-flight semantics without locks at the call site. A frame time that moves
/// backwards (a new recording's time base) resets the cadence clock instead of stalling.
final class FrameTap: @unchecked Sendable {
    let label: String
    private let continuation: AsyncStream<CameraFrame>.Continuation
    private let task: Task<Void, Never>
    private let counters = FrameTapCounters()

    fileprivate init(
        label: String,
        minimumInterval: TimeInterval,
        consumer: @escaping @Sendable (CameraFrame) async -> Void
    ) {
        self.label = label
        let (stream, continuation) = AsyncStream<CameraFrame>.makeStream(
            bufferingPolicy: .bufferingNewest(1)
        )
        self.continuation = continuation
        let counters = self.counters
        self.task = Task {
            var lastConsumedTime: TimeInterval = -.infinity
            for await frame in stream {
                counters.recordReachedLoop()
                if frame.time < lastConsumedTime { lastConsumedTime = -.infinity }
                guard frame.time - lastConsumedTime >= minimumInterval else {
                    counters.recordCadenceDrop()
                    continue
                }
                lastConsumedTime = frame.time
                let start = DispatchTime.now()
                await consumer(frame)
                let latency = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000_000
                counters.recordConsumed(frameTime: frame.time, latency: latency)
            }
        }
    }

    fileprivate func offer(_ frame: CameraFrame) {
        counters.recordOffered()
        continuation.yield(frame)
    }

    /// A thread-safe snapshot of this tap's throughput, for the perf HUD / logging.
    func stats() -> FrameTapStats {
        counters.snapshot()
    }

    func invalidate() {
        continuation.finish()
        task.cancel()
    }
}
