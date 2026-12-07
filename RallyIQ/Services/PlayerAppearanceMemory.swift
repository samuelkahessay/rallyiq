import Foundation

/// What the tracker remembers about how each Player is dressed, for one Session.
///
/// Keyed by slot, so "You" (a slot choice) stays You as long as the slot keeps following the same
/// body. The reference survives a Player leaving the frame: that is what lets a returning Player
/// be put back in the right slot. It is cleared with the tracker and never stored.
struct PlayerAppearanceMemory: Equatable, Sendable {
    struct Configuration: Equatable, Sendable {
        /// Share of a new clean observation folded into a slot's reference each tick. At the
        /// detector's ~5 Hz this follows lighting drift over a few seconds yet cannot be pulled
        /// far by one bad frame.
        var adaptationRate: Double = 0.08
        /// Below this Hellinger distance between the two references the Players dress alike, and
        /// appearance carries no weight.
        var minimumSeparation: Double = 0.25
        /// At or above this distance appearance carries its full weight; in between it ramps.
        var fullSeparation: Double = 0.5
        /// Metres of position cost one unit of appearance distance is worth at full weight.
        /// Position still wins when it is unambiguous: a pairing that is 1.5 m worse on the court
        /// plane overrides even a maximal appearance mismatch.
        var weightMetersPerDistance: Double = 1.5
    }

    private(set) var references: [CourtPlayerSlot: PlayerAppearanceSignature] = [:]
    let configuration: Configuration

    init(configuration: Configuration = Configuration()) {
        self.configuration = configuration
    }

    mutating func reset() {
        references.removeAll()
    }

    /// 0 when the Players' references are missing or too alike to separate them, 1 when they
    /// clearly differ, ramping between.
    var discriminability: Double {
        guard let first = references[.player1],
              let second = references[.player2],
              let separation = first.distance(to: second) else { return 0 }
        let span = max(configuration.fullSeparation - configuration.minimumSeparation, 0.001)
        return min(max((separation - configuration.minimumSeparation) / span, 0), 1)
    }

    /// Distance of `signature` from the slot's reference, nil without evidence on either side.
    func mismatch(of signature: PlayerAppearanceSignature?, with slot: CourtPlayerSlot) -> Double? {
        guard let signature, let reference = references[slot] else { return nil }
        return reference.distance(to: signature)
    }

    /// Extra assignment cost, in metres, for putting `signature` in `slot`. Zero when there is no
    /// evidence or the Players are not separable, so the tracker then behaves exactly as it does
    /// on position alone.
    func cost(of signature: PlayerAppearanceSignature?, in slot: CourtPlayerSlot) -> Double {
        guard let mismatch = mismatch(of: signature, with: slot) else { return 0 }
        return configuration.weightMetersPerDistance * discriminability * mismatch
    }

    /// Folds a clean observation into the slot's reference.
    mutating func observe(_ signature: PlayerAppearanceSignature?, in slot: CourtPlayerSlot) {
        guard let signature, signature.hasEvidence else { return }
        if let reference = references[slot] {
            references[slot] = reference.blended(toward: signature, rate: configuration.adaptationRate)
        } else {
            references[slot] = signature
        }
    }
}
