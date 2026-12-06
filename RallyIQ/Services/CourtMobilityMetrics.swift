import Foundation
import simd

struct CourtPlayerMobility: Equatable, Sendable {
    var slot: CourtPlayerSlot
    var distanceM: Double
    var observedTimeSeconds: TimeInterval
    var tControlSeconds: TimeInterval
    var tControlShare: Double
    var latestReturnToTSeconds: TimeInterval?
    var averageReturnToTSeconds: TimeInterval?
    var returnToTCount: Int
    var validSampleCount: Int
}

struct CourtMobilitySnapshot: Equatable, Sendable {
    var players: [CourtPlayerMobility] = []

    var isEmpty: Bool {
        players.isEmpty
    }

    func player(_ slot: CourtPlayerSlot) -> CourtPlayerMobility? {
        players.first { $0.slot == slot }
    }
}

struct CourtMobilityAccumulator: Sendable {
    struct Configuration: Sendable {
        var tControlRadiusM: Double = 1.5
        var returnToTRadiusM: Double = 1.0
    }

    private struct PlayerState: Sendable {
        var lastPositionM: SIMD2<Double>
        var lastTime: TimeInterval
        var lastWasInsideTControl: Bool
        var wasInsideReturnZone: Bool
        var pendingReturnStartTime: TimeInterval?
        var distanceM: Double = 0
        var observedTimeSeconds: TimeInterval = 0
        var tControlSeconds: TimeInterval = 0
        var latestReturnToTSeconds: TimeInterval?
        var totalReturnToTSeconds: TimeInterval = 0
        var returnToTCount: Int = 0
        var validSampleCount: Int = 1
        /// Set when the slot coasts or goes absent, so the next real measurement re-baselines
        /// instead of integrating the whole occlusion gap as distance / T-control time.
        var isGapped: Bool = false
    }

    private var configuration: Configuration
    private var states: [CourtPlayerSlot: PlayerState] = [:]

    init(configuration: Configuration = Configuration()) {
        self.configuration = configuration
    }

    var snapshot: CourtMobilitySnapshot {
        CourtMobilitySnapshot(
            players: CourtPlayerSlot.allCases.compactMap { slot in
                guard let state = states[slot] else { return nil }
                let averageReturn = state.returnToTCount > 0
                    ? state.totalReturnToTSeconds / Double(state.returnToTCount)
                    : nil
                return CourtPlayerMobility(
                    slot: slot,
                    distanceM: state.distanceM,
                    observedTimeSeconds: state.observedTimeSeconds,
                    tControlSeconds: state.tControlSeconds,
                    tControlShare: state.observedTimeSeconds > 0
                        ? state.tControlSeconds / state.observedTimeSeconds
                        : 0,
                    latestReturnToTSeconds: state.latestReturnToTSeconds,
                    averageReturnToTSeconds: averageReturn,
                    returnToTCount: state.returnToTCount,
                    validSampleCount: state.validSampleCount
                )
            }
        )
    }

    mutating func reset() {
        states.removeAll()
    }

    mutating func update(with tracking: CourtTrackingSnapshot) -> CourtMobilitySnapshot {
        let present = Set(tracking.players.map(\.slot))
        for player in tracking.players {
            if player.isCoasting {
                // Occluded/predicted this tick: don't integrate, and mark the slot so the next real
                // measurement re-baselines rather than teleporting across the gap.
                markGapped(player.slot)
            } else {
                update(player: player, time: tracking.time)
            }
        }
        // A slot that vanished from tracking entirely (dropped, or lost then re-seeded) is also a gap.
        for slot in CourtPlayerSlot.allCases where !present.contains(slot) {
            markGapped(slot)
        }
        return snapshot
    }

    private mutating func markGapped(_ slot: CourtPlayerSlot) {
        states[slot]?.isGapped = true
    }

    private mutating func update(player: CourtTrackedPlayer, time: TimeInterval) {
        let isInsideTControl = player.tDistanceM <= configuration.tControlRadiusM
        let isInsideReturnZone = player.tDistanceM <= configuration.returnToTRadiusM

        guard var state = states[player.slot] else {
            states[player.slot] = PlayerState(
                lastPositionM: player.courtPositionM,
                lastTime: time,
                lastWasInsideTControl: isInsideTControl,
                wasInsideReturnZone: isInsideReturnZone,
                pendingReturnStartTime: isInsideReturnZone ? nil : time
            )
            return
        }

        if state.isGapped {
            // Re-acquired after a coast/absence: re-anchor position and time WITHOUT integrating the
            // unobserved gap, so distance doesn't teleport and T-control isn't back-filled across the
            // blackout. Don't resume a return-to-T that straddled the gap either.
            state.lastPositionM = player.courtPositionM
            state.lastTime = time
            state.lastWasInsideTControl = isInsideTControl
            state.wasInsideReturnZone = isInsideReturnZone
            state.pendingReturnStartTime = isInsideReturnZone ? nil : time
            state.validSampleCount += 1
            state.isGapped = false
            states[player.slot] = state
            return
        }

        let dt = max(0, time - state.lastTime)
        if dt > 0 {
            state.observedTimeSeconds += dt
            if state.lastWasInsideTControl {
                state.tControlSeconds += dt
            }
            state.distanceM += simd_length(player.courtPositionM - state.lastPositionM)
        }

        if state.pendingReturnStartTime == nil,
           state.wasInsideReturnZone,
           !isInsideReturnZone {
            state.pendingReturnStartTime = time
        } else if let startTime = state.pendingReturnStartTime,
                  isInsideReturnZone {
            let duration = max(0, time - startTime)
            state.latestReturnToTSeconds = duration
            state.totalReturnToTSeconds += duration
            state.returnToTCount += 1
            state.pendingReturnStartTime = nil
        }

        state.lastPositionM = player.courtPositionM
        state.lastTime = time
        state.lastWasInsideTControl = isInsideTControl
        state.wasInsideReturnZone = isInsideReturnZone
        state.validSampleCount += 1
        states[player.slot] = state
    }
}
