import simd
@testable import RallyIQ

/// A hand-labeled identity: the Player wearing the clothes noted for A or for B at the start of a clip.
enum LabeledIdentity: String, Codable, Sendable {
    case a = "A"
    case b = "B"
}

/// One hand-labeled Player on one frame, with the feet mapped onto the court.
struct IdentityLabel: Equatable, Sendable {
    var identity: LabeledIdentity
    var positionM: SIMD2<Double>
}

/// What the tracker reported on one replayed tick.
struct IdentityReplayTick: Equatable, Sendable {
    var index: Int
    var slots: [CourtPlayerSlot: SIMD2<Double>]
    /// Slots holding a predicted position because no detection was assigned to them this tick.
    var coasting: Set<CourtPlayerSlot>
    var identityUncertain: Bool
}

struct IdentityScore: Equatable, Sendable, Encodable {
    var ticks = 0
    var labeledFrames = 0
    var labeledPlayers = 0
    /// Labeled frames on which at least one measured slot has moved to the other Player.
    var swaps = 0
    /// Swaps for which `identityUncertain` was raised on a tick since the previous labeled frame.
    var flaggedSwaps = 0
    /// Labeled frames on which at least one labeled Player has no slot within the match gate.
    var missingFrames = 0
    var uncertainTicks = 0
    var swapFrameIndices: [Int] = []
    var tickSeconds = 0.0

    var minutes: Double {
        Double(ticks) * tickSeconds / 60
    }

    var swapsPerMinute: Double {
        minutes > 0 ? Double(swaps) / minutes : 0
    }

    static func + (lhs: IdentityScore, rhs: IdentityScore) -> IdentityScore {
        IdentityScore(
            ticks: lhs.ticks + rhs.ticks,
            labeledFrames: lhs.labeledFrames + rhs.labeledFrames,
            labeledPlayers: lhs.labeledPlayers + rhs.labeledPlayers,
            swaps: lhs.swaps + rhs.swaps,
            flaggedSwaps: lhs.flaggedSwaps + rhs.flaggedSwaps,
            missingFrames: lhs.missingFrames + rhs.missingFrames,
            uncertainTicks: lhs.uncertainTicks + rhs.uncertainTicks,
            swapFrameIndices: [],
            tickSeconds: rhs.tickSeconds
        )
    }
}

/// Scores a replay against hand labels.
///
/// On each labeled frame the slots are matched to the labeled Players by the cheapest one-to-one
/// pairing within `matchGateM` on the court. A labeled Player with no slot in that pairing is missing.
/// For swaps only the slots measured on that frame are matched: a coasting slot holds a predicted
/// position and follows nobody. A slot takes the identity it is first matched to as its own. Each
/// later labeled frame on which a slot is matched to the other identity counts one swap, and the slot
/// then follows that identity, so swapping back counts again.
enum PlayerIdentityScorer {
    static func score(
        ticks: [IdentityReplayTick],
        labels: [Int: [IdentityLabel]],
        tickSeconds: Double,
        matchGateM: Double = 0.75
    ) -> IdentityScore {
        var score = IdentityScore(ticks: ticks.count, tickSeconds: tickSeconds)
        score.uncertainTicks = ticks.filter(\.identityUncertain).count
        var following: [CourtPlayerSlot: LabeledIdentity] = [:]
        var uncertainSinceLastLabel = false

        for tick in ticks.sorted(by: { $0.index < $1.index }) {
            uncertainSinceLastLabel = uncertainSinceLastLabel || tick.identityUncertain
            guard let players = labels[tick.index] else { continue }
            score.labeledFrames += 1
            score.labeledPlayers += players.count

            if match(tick.slots, players, gateM: matchGateM).count < players.count { score.missingFrames += 1 }
            let pairs = match(tick.slots.filter { !tick.coasting.contains($0.key) }, players, gateM: matchGateM)
            var swapped = false
            for (slot, identity) in pairs {
                if let previous = following[slot], previous != identity { swapped = true }
                following[slot] = identity
            }
            if swapped {
                score.swaps += 1
                score.swapFrameIndices.append(tick.index)
                if uncertainSinceLastLabel { score.flaggedSwaps += 1 }
            }
            uncertainSinceLastLabel = false
        }
        return score
    }

    /// The cheapest one-to-one pairing of slots to labeled Players in which every pair is within
    /// the gate, preferring more pairs over a lower total distance.
    private static func match(
        _ slots: [CourtPlayerSlot: SIMD2<Double>],
        _ players: [IdentityLabel],
        gateM: Double
    ) -> [CourtPlayerSlot: LabeledIdentity] {
        let slotList = CourtPlayerSlot.allCases.filter { slots[$0] != nil }
        var best: (pairs: [CourtPlayerSlot: LabeledIdentity], cost: Double) = ([:], 0)
        func search(_ slotIndex: Int, _ used: Set<Int>, _ pairs: [CourtPlayerSlot: LabeledIdentity], _ cost: Double) {
            if pairs.count > best.pairs.count || (pairs.count == best.pairs.count && cost < best.cost) {
                best = (pairs, cost)
            }
            guard slotIndex < slotList.count else { return }
            let slot = slotList[slotIndex]
            search(slotIndex + 1, used, pairs, cost)
            for (index, player) in players.enumerated() where !used.contains(index) {
                let distance = simd_distance(slots[slot]!, player.positionM)
                guard distance <= gateM else { continue }
                var next = pairs
                next[slot] = player.identity
                search(slotIndex + 1, used.union([index]), next, cost + distance)
            }
        }
        search(0, [], [:], 0)
        return best.pairs
    }
}
