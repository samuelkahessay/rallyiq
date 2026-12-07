import CoreGraphics
import Foundation
import simd

struct CourtPlayerTracker: Sendable {
    struct Configuration: Sendable {
        var velocityDecayTau: TimeInterval = 0.5
        var velocityEmaAlpha: Double = 0.35
        var ambiguityMarginM: Double = 0.3
        var baseJumpGateM: Double = 0.5
        var maxSpeedMPS: Double = 6.0
        var missedTickGateWideningM: Double = 0.5
        var lostAfterSeconds: TimeInterval = 1.2
        var outOfCourtMarginM: Double = 0.35
        var seedTicksRequired: Int = 2
        /// Minimum court-plane separation between a surviving track and a spare
        /// (unassigned, in-court) detection before the lost slot may re-seed from
        /// it. Guards against adopting a duplicate/ghost detection of the surviving
        /// player as the missing player.
        var readoptionSeparationM: Double = 1.5
        /// Minimum detector confidence for a detection to be treated as a live
        /// candidate. Mirrors the auto-seed floor so a low-confidence flicker can
        /// neither seed a track nor hijack a live one.
        var minimumConfidence: Double = 0.35
        var maxTrailPoints: Int = 18
        /// How Players' clothing colours enter assignment; see `PlayerAppearanceMemory`.
        var appearance = PlayerAppearanceMemory.Configuration()
        /// Appearance distance by which one reading must beat another before appearance alone
        /// settles which Player is which where position says nothing (a re-seed after both left,
        /// or a returning Player who looks like the lost slot rather than the survivor).
        var appearanceDecisionMargin: Double = 0.15
        /// A detection is learned from only when no other Player is within this court-plane
        /// distance, or boxes overlap: a crowded crop holds both Players' clothes.
        var cleanObservationSeparationM: Double = 0.5
    }

    private struct Candidate: Sendable, Equatable {
        var detection: CourtPlayerDetection
        var courtPositionM: SIMD2<Double>
    }

    private struct TrackState: Sendable, Equatable {
        var slot: CourtPlayerSlot
        var courtPositionM: SIMD2<Double>
        var velocityMPS: SIMD2<Double> = .zero
        /// Last detector-measured court position. Unlike `courtPositionM` this never
        /// advances during prediction/coasting, so velocity can be estimated from real
        /// measurement-to-measurement displacement instead of the filter's own
        /// innovation (which systematically underestimates speed).
        var lastMeasuredPositionM: SIMD2<Double>
        var footpointPx: CourtPoint
        var pixelRect: CGRect
        var confidence: Double
        /// Time of the last detector measurement; also the timestamp for
        /// `lastMeasuredPositionM`.
        var lastSeenTime: TimeInterval
        var lastUpdateTime: TimeInterval
        var missedTicks: Int = 0
        var isCoasting: Bool = false
        var trailM: [SIMD2<Double>]
    }

    private var configuration: Configuration
    /// What each slot's Player is wearing, learned from clean ticks and kept across a Player
    /// leaving the frame so a returning Player can be put back in the right slot.
    private var appearanceMemory: PlayerAppearanceMemory
    /// Where each slot's Player was last measured before the slot was lost. Like the appearance
    /// memory, it lets a Player who comes back where they disappeared return to their own slot.
    private var lastSeenWhenLostM: [CourtPlayerSlot: SIMD2<Double>] = [:]
    private var tracks: [CourtPlayerSlot: TrackState] = [:]
    private var consecutiveTwoDetectionTicks = 0
    private var swapRiskCount = 0
    /// Ticks left during which snapshots stay flagged `identityUncertain` after a
    /// lost slot was re-adopted from a spare detection (the slot identity is a
    /// guess). Sized by `seedTicksRequired`, the existing debounce window.
    private var identityUncertainTicksRemaining = 0
    /// Whether the tracker has seeded at least once this session. A first seed has no prior identity
    /// to confuse; a re-seed after a full dropout guesses which player is which.
    private var hasSeededBefore = false
    /// Consecutive ticks a lost slot has seen a spare closer than
    /// `readoptionSeparationM` to the survivor. A near spare could be a ghost
    /// duplicate, so it is only re-adopted once it has persisted for
    /// `seedTicksRequired` ticks (two players genuinely standing close).
    private var nearReadoptionTicks = 0

    init(configuration: Configuration = Configuration()) {
        self.configuration = configuration
        self.appearanceMemory = PlayerAppearanceMemory(configuration: configuration.appearance)
    }

    mutating func reset() {
        appearanceMemory.reset()
        lastSeenWhenLostM.removeAll()
        tracks.removeAll()
        consecutiveTwoDetectionTicks = 0
        swapRiskCount = 0
        identityUncertainTicksRemaining = 0
        hasSeededBefore = false
        nearReadoptionTicks = 0
    }

    mutating func update(
        detections: [CourtPlayerDetection],
        time: TimeInterval,
        homography: CourtHomography,
        calibrationQuality: CalibrationQuality = .full
    ) -> CourtTrackingSnapshot {
        let candidates = validCandidates(from: detections, homography: homography)
        var diagnostics = CourtTrackingDiagnostics(
            validDetectionCount: candidates.count,
            rejectedDetectionCount: detections.count - candidates.count
        )

        guard !tracks.isEmpty else {
            seedIfReady(candidates: candidates, time: time)
            // A re-seed on this tick is an identity guess; flag its snapshot too (subsequent seeded
            // ticks keep flagging until the counter drains via the block near the end of update).
            if identityUncertainTicksRemaining > 0 {
                diagnostics.identityUncertain = true
            }
            return snapshot(time: time, homography: homography, calibrationQuality: calibrationQuality, diagnostics: diagnostics)
        }

        let predictions = predictedTracks(at: time)
        // With one slot already lost, a detection that is the lost Player returning must not drag the
        // survivor's track onto it.
        let assignable = tracks.count == 1
            ? candidates.filter { !isAbsentPlayerReturning($0, predictions: predictions) }
            : candidates
        let assignments = assign(candidates: assignable, to: predictions, time: time, diagnostics: &diagnostics)
        if survivorTookDetectionTheLostPlayerCouldOwn(assignments, predictions: predictions) {
            diagnostics.identityUncertain = true
            swapRiskCount += 1
        }
        var updated: [CourtPlayerSlot: TrackState] = [:]

        for slot in CourtPlayerSlot.allCases {
            guard let track = predictions[slot] else { continue }
            if let candidate = assignments[slot] {
                updated[slot] = update(track, with: candidate, time: time)
            } else if time - track.lastSeenTime <= configuration.lostAfterSeconds {
                updated[slot] = coast(track, time: time)
            } else {
                lastSeenWhenLostM[slot] = track.lastMeasuredPositionM
            }
        }

        tracks = updated
        if !diagnostics.identityUncertain {
            learnAppearance(assignments: assignments, candidates: candidates, predictions: predictions)
        }
        readoptLostSlotIfPossible(candidates: candidates, assignments: assignments, time: time)
        // The seed debounce counts only consecutive two-candidate ticks observed
        // while unseeded (see `seedIfReady`); any tick spent on this seeded path
        // resets it, so a simultaneous total track loss cannot seed instantly.
        consecutiveTwoDetectionTicks = 0
        if identityUncertainTicksRemaining > 0 {
            diagnostics.identityUncertain = true
            identityUncertainTicksRemaining -= 1
        }
        diagnostics.swapRiskCount = swapRiskCount
        return snapshot(time: time, homography: homography, calibrationQuality: calibrationQuality, diagnostics: diagnostics)
    }

    private func validCandidates(
        from detections: [CourtPlayerDetection],
        homography: CourtHomography
    ) -> [Candidate] {
        detections.compactMap { detection -> Candidate? in
            guard detection.confidence >= configuration.minimumConfidence else { return nil }
            let courtPosition = homography.courtMeters(forPixel: detection.footpoint)
            guard isInsideCourtMargin(courtPosition) else { return nil }
            return Candidate(detection: detection, courtPositionM: courtPosition)
        }
        .sorted {
            if abs($0.courtPositionM.x - $1.courtPositionM.x) > 0.001 {
                return $0.courtPositionM.x < $1.courtPositionM.x
            }
            return $0.detection.confidence > $1.detection.confidence
        }
        .prefix(2)
        .map { $0 }
    }

    private func isInsideCourtMargin(_ point: SIMD2<Double>) -> Bool {
        let margin = configuration.outOfCourtMarginM
        return point.x >= -margin
            && point.x <= Double(SquashCourtGeometry.courtWidthM) + margin
            && point.y >= -margin
            && point.y <= Double(SquashCourtGeometry.courtLengthM) + margin
    }

    private mutating func seedIfReady(candidates: [Candidate], time: TimeInterval) {
        guard candidates.count >= 2 else {
            consecutiveTwoDetectionTicks = 0
            return
        }

        consecutiveTwoDetectionTicks += 1
        guard consecutiveTwoDetectionTicks >= configuration.seedTicksRequired else {
            return
        }

        // Court side decides which Player is which unless clothing, remembered from before the
        // dropout, says otherwise.
        let order = appearanceOrder(of: candidates)
        let first = order.swapped ? candidates[1] : candidates[0]
        let second = order.swapped ? candidates[0] : candidates[1]
        tracks[.player1] = seededTrack(slot: .player1, candidate: first, time: time)
        tracks[.player2] = seededTrack(slot: .player2, candidate: second, time: time)
        // A re-seed after a previous population is an identity GUESS when only court side
        // decided it — a full dropout lost which player was which. Flag the next few snapshots
        // uncertain, exactly as readoptLostSlotIfPossible does. The first seed of a session has no
        // prior identity to confuse, so it stays certain, and so does a re-seed that clothing settled.
        if hasSeededBefore, !order.decidedByAppearance {
            identityUncertainTicksRemaining = configuration.seedTicksRequired
        }
        hasSeededBefore = true
        learnAppearance(
            assignments: [.player1: first, .player2: second],
            candidates: candidates,
            predictions: [:]
        )
    }

    /// Whether the two candidates, listed court-left to court-right, belong in swapped slots
    /// according to remembered clothing. Court side wins unless the evidence is decisive.
    private func appearanceOrder(of candidates: [Candidate]) -> (swapped: Bool, decidedByAppearance: Bool) {
        guard candidates.count == 2, appearanceMemory.discriminability > 0,
              let direct1 = appearanceMemory.mismatch(of: candidates[0].detection.appearance, with: .player1),
              let direct2 = appearanceMemory.mismatch(of: candidates[1].detection.appearance, with: .player2),
              let swapped1 = appearanceMemory.mismatch(of: candidates[1].detection.appearance, with: .player1),
              let swapped2 = appearanceMemory.mismatch(of: candidates[0].detection.appearance, with: .player2) else {
            return (false, false)
        }
        let direct = direct1 + direct2
        let swapped = swapped1 + swapped2
        let margin = configuration.appearanceDecisionMargin
        if swapped + margin < direct { return (true, true) }
        if direct + margin < swapped { return (false, true) }
        return (false, false)
    }

    /// Folds each assigned detection's clothing into its slot's reference, but only from clean
    /// observations: no other Player close enough to share the crop.
    private mutating func learnAppearance(
        assignments: [CourtPlayerSlot: Candidate],
        candidates: [Candidate],
        predictions: [CourtPlayerSlot: TrackState]
    ) {
        for (slot, candidate) in assignments where candidate.detection.appearance != nil {
            let crowdedByDetection = candidates.contains { other in
                other.detection.id != candidate.detection.id && isCrowding(other.courtPositionM, other.detection.pixelRect, candidate)
            }
            let crowdedByTrack = predictions.contains { otherSlot, other in
                otherSlot != slot && isCrowding(other.courtPositionM, other.pixelRect, candidate)
            }
            guard !crowdedByDetection, !crowdedByTrack else { continue }
            appearanceMemory.observe(candidate.detection.appearance, in: slot)
        }
    }

    private func isCrowding(_ position: SIMD2<Double>, _ pixelRect: CGRect, _ candidate: Candidate) -> Bool {
        simd_length(position - candidate.courtPositionM) < configuration.cleanObservationSeparationM
            || pixelRect.intersects(candidate.detection.pixelRect)
    }

    /// True when `candidate` is the Player whose track is lost coming back rather than the survivor
    /// moving: it looks like the lost Player clearly more than like the survivor, or it stands nearer
    /// to where the lost Player was last seen than to the survivor's predicted position by more than
    /// `ambiguityMarginM`. Only meaningful while exactly one slot is tracked.
    private func isAbsentPlayerReturning(_ candidate: Candidate, predictions: [CourtPlayerSlot: TrackState]) -> Bool {
        guard let (survivor, absent) = survivorAndAbsentSlot() else { return false }
        if appearancePrefers(candidate, slot: absent, over: survivor) { return true }
        return lostPlayerLead(of: candidate, predictions: predictions).map { $0 > configuration.ambiguityMarginM } ?? false
    }

    /// True when the survivor kept a detection that position alone cannot tell from the lost Player
    /// returning, and clothing does not settle it: the same doubt the two-slot assignment flags.
    private func survivorTookDetectionTheLostPlayerCouldOwn(
        _ assignments: [CourtPlayerSlot: Candidate],
        predictions: [CourtPlayerSlot: TrackState]
    ) -> Bool {
        guard let (survivor, absent) = survivorAndAbsentSlot(),
              let candidate = assignments[survivor],
              let lead = lostPlayerLead(of: candidate, predictions: predictions) else { return false }
        return lead >= -configuration.ambiguityMarginM
            && !appearancePrefers(candidate, slot: survivor, over: absent)
    }

    /// How much nearer `candidate` stands to where the lost Player was last seen than to the
    /// survivor's predicted position, in metres. Nil unless exactly one slot is tracked and the other
    /// was seen before it was lost.
    private func lostPlayerLead(of candidate: Candidate, predictions: [CourtPlayerSlot: TrackState]) -> Double? {
        guard let (survivor, absent) = survivorAndAbsentSlot(),
              let lastSeen = lastSeenWhenLostM[absent],
              let predicted = predictions[survivor] else { return nil }
        return distance(predicted, candidate) - simd_distance(candidate.courtPositionM, lastSeen)
    }

    private func survivorAndAbsentSlot() -> (survivor: CourtPlayerSlot, absent: CourtPlayerSlot)? {
        guard tracks.count == 1,
              let survivor = tracks.keys.first,
              let absent = CourtPlayerSlot.allCases.first(where: { $0 != survivor }) else { return nil }
        return (survivor, absent)
    }

    private func appearancePrefers(_ candidate: Candidate, slot: CourtPlayerSlot, over other: CourtPlayerSlot) -> Bool {
        guard appearanceMemory.discriminability >= 0.5,
              let preferred = appearanceMemory.mismatch(of: candidate.detection.appearance, with: slot),
              let rival = appearanceMemory.mismatch(of: candidate.detection.appearance, with: other) else { return false }
        return preferred + configuration.appearanceDecisionMargin < rival
    }

    private func seededTrack(slot: CourtPlayerSlot, candidate: Candidate, time: TimeInterval) -> TrackState {
        TrackState(
            slot: slot,
            courtPositionM: candidate.courtPositionM,
            lastMeasuredPositionM: candidate.courtPositionM,
            footpointPx: candidate.detection.footpoint,
            pixelRect: candidate.detection.pixelRect,
            confidence: candidate.detection.confidence,
            lastSeenTime: time,
            lastUpdateTime: time,
            trailM: [candidate.courtPositionM]
        )
    }

    private func predictedTracks(at time: TimeInterval) -> [CourtPlayerSlot: TrackState] {
        Dictionary(uniqueKeysWithValues: tracks.map { slot, track in
            let dt = max(0, time - track.lastUpdateTime)
            let decay = exp(-dt / max(configuration.velocityDecayTau, 0.001))
            var predicted = track
            // Advance the position with the decayed velocity, but keep the stored
            // velocity undecayed here: decay is a coasting behavior (applied in
            // `coast`). A measurement update must blend against the undecayed
            // estimate, otherwise the filter converges below the true speed.
            predicted.courtPositionM = track.courtPositionM + track.velocityMPS * decay * dt
            return (slot, predicted)
        })
    }

    /// Chooses the globally optimal injective slot-to-candidate pairing over the
    /// full (at most 2 slots by 2 candidates) assignment space. Every returned
    /// pairing has passed the jump gate (`isPlausible`), so a lone detection near
    /// player 2's prediction goes to player 2 even though player 1 enumerates
    /// first, and a slot whose pairing fails the gate never consumes a candidate
    /// that another slot could plausibly use. The 2x2 case keeps the
    /// ambiguity-margin hysteresis: the identity-preserving (direct) pairing wins
    /// unless swapping is better by more than the margin.
    private mutating func assign(
        candidates: [Candidate],
        to predictions: [CourtPlayerSlot: TrackState],
        time: TimeInterval,
        diagnostics: inout CourtTrackingDiagnostics
    ) -> [CourtPlayerSlot: Candidate] {
        guard !candidates.isEmpty else { return [:] }

        let slots = CourtPlayerSlot.allCases.compactMap { predictions[$0] == nil ? nil : $0 }
        guard !slots.isEmpty else { return [:] }

        if slots.count == 2, candidates.count == 2,
           let first = predictions[slots[0]], let second = predictions[slots[1]] {
            let direct = matchCost(slots[0], first, candidates[0]) + matchCost(slots[1], second, candidates[1])
            let swapped = matchCost(slots[0], first, candidates[1]) + matchCost(slots[1], second, candidates[0])
            let candidateSeparation = simd_length(candidates[0].courtPositionM - candidates[1].courtPositionM)
            if abs(direct - swapped) <= configuration.ambiguityMarginM
                || candidateSeparation <= configuration.ambiguityMarginM {
                diagnostics.identityUncertain = true
                swapRiskCount += 1
            }
            let directPairs: [CourtPlayerSlot: Candidate] = [slots[0]: candidates[0], slots[1]: candidates[1]]
            let swappedPairs: [CourtPlayerSlot: Candidate] = [slots[0]: candidates[1], slots[1]: candidates[0]]
            let directPlausible = allPairsPlausible(directPairs, predictions: predictions, time: time)
            let swappedPlausible = allPairsPlausible(swappedPairs, predictions: predictions, time: time)
            switch (directPlausible, swappedPlausible) {
            case (true, true):
                // Hysteresis: keep identities unless swapping is decisively better.
                return swapped + configuration.ambiguityMarginM < direct ? swappedPairs : directPairs
            case (true, false):
                return directPairs
            case (false, true):
                return swappedPairs
            case (false, false):
                break // Fall through to the best single gate-passing pair below.
            }
        }

        // At most one pairing can be made in every remaining case: a lone
        // candidate, a lone slot, or a 2x2 in which both full pairings failed the
        // gate (two disjoint plausible pairs would form a plausible full pairing,
        // handled above). Exhaustively score every gate-passing pair and take the
        // cheapest, so the lone candidate reaches whichever slot fits it best.
        var best: (slot: CourtPlayerSlot, candidate: Candidate, cost: Double)?
        var plausibleCosts: [Double] = []
        for slot in slots {
            guard let track = predictions[slot] else { continue }
            for candidate in candidates where isPlausible(candidate, for: track, time: time) {
                let cost = matchCost(slot, track, candidate)
                plausibleCosts.append(cost)
                if cost < (best?.cost ?? .infinity) {
                    best = (slot, candidate, cost)
                }
            }
        }
        guard let best else { return [:] }
        let sortedCosts = plausibleCosts.sorted()
        if !diagnostics.identityUncertain,
           sortedCosts.count > 1, sortedCosts[1] - sortedCosts[0] <= configuration.ambiguityMarginM {
            diagnostics.identityUncertain = true
            swapRiskCount += 1
        }
        return [best.slot: best.candidate]
    }

    private func allPairsPlausible(
        _ pairs: [CourtPlayerSlot: Candidate],
        predictions: [CourtPlayerSlot: TrackState],
        time: TimeInterval
    ) -> Bool {
        pairs.allSatisfy { slot, candidate in
            guard let track = predictions[slot] else { return false }
            return isPlausible(candidate, for: track, time: time)
        }
    }

    /// Re-seeds a lost slot while the other survives: seeding normally requires an
    /// empty tracker, so without this a slot that expired mid-rally could never
    /// come back. A spare (unassigned, in-court) detection at least
    /// `readoptionSeparationM` from the surviving track is adopted immediately as
    /// the missing player. A spare closer than that could be a ghost duplicate of
    /// the survivor, so it is only adopted once it has persisted for
    /// `seedTicksRequired` consecutive ticks (two players genuinely standing
    /// close). Either way the identity is a guess, so snapshots are flagged
    /// uncertain for the next `seedTicksRequired` ticks.
    private mutating func readoptLostSlotIfPossible(
        candidates: [Candidate],
        assignments: [CourtPlayerSlot: Candidate],
        time: TimeInterval
    ) {
        guard tracks.count == 1,
              let survivor = tracks.values.first,
              let missingSlot = CourtPlayerSlot.allCases.first(where: { tracks[$0] == nil }) else {
            nearReadoptionTicks = 0
            return
        }
        let assignedIDs = Set(assignments.values.map(\.detection.id))
        // A spare that looks like the survivor and not like the lost Player is a duplicate or a
        // bystander, not the lost Player coming back.
        let spares = candidates.filter {
            !assignedIDs.contains($0.detection.id)
                && !appearancePrefers($0, slot: survivor.slot, over: missingSlot)
        }

        // A well-separated spare is unambiguously the other player — adopt at once.
        if let farSpare = spares
            .filter({ simd_length($0.courtPositionM - survivor.courtPositionM) >= configuration.readoptionSeparationM })
            .max(by: { $0.detection.confidence < $1.detection.confidence }) {
            nearReadoptionTicks = 0
            readopt(farSpare, into: missingSlot, time: time)
            return
        }

        // Otherwise only a near spare exists. Debounce it: require persistence
        // across `seedTicksRequired` ticks before trusting it as a second player.
        guard let nearSpare = spares.max(by: { $0.detection.confidence < $1.detection.confidence }) else {
            nearReadoptionTicks = 0
            return
        }
        nearReadoptionTicks += 1
        guard nearReadoptionTicks >= configuration.seedTicksRequired else { return }
        nearReadoptionTicks = 0
        readopt(nearSpare, into: missingSlot, time: time)
    }

    private mutating func readopt(_ spare: Candidate, into slot: CourtPlayerSlot, time: TimeInterval) {
        tracks[slot] = seededTrack(slot: slot, candidate: spare, time: time)
        identityUncertainTicksRemaining = configuration.seedTicksRequired
    }

    /// Court-plane distance in metres plus the clothing mismatch priced in metres. The appearance
    /// term is zero without signatures or when the Players dress alike, which leaves position alone.
    private func matchCost(_ slot: CourtPlayerSlot, _ track: TrackState, _ candidate: Candidate) -> Double {
        distance(track, candidate) + appearanceMemory.cost(of: candidate.detection.appearance, in: slot)
    }

    private func distance(_ track: TrackState, _ candidate: Candidate) -> Double {
        simd_length(track.courtPositionM - candidate.courtPositionM)
    }

    private func isPlausible(_ candidate: Candidate, for track: TrackState, time: TimeInterval) -> Bool {
        let dt = max(0, time - track.lastUpdateTime)
        let gate = configuration.maxSpeedMPS * dt
            + configuration.baseJumpGateM
            + Double(track.missedTicks) * configuration.missedTickGateWideningM
        return distance(track, candidate) <= gate
    }

    private func update(_ track: TrackState, with candidate: Candidate, time: TimeInterval) -> TrackState {
        // Velocity is measured as displacement between consecutive MEASUREMENTS
        // (`lastMeasuredPositionM` at `lastSeenTime`), never against the advanced
        // prediction: differencing against the prediction measures the innovation
        // and converges to a fraction of the true speed.
        let dt = time - track.lastSeenTime
        let alpha = min(max(configuration.velocityEmaAlpha, 0), 1)
        var velocity = track.velocityMPS
        if dt > 0.001 {
            let measuredVelocity = (candidate.courtPositionM - track.lastMeasuredPositionM) / dt
            velocity = track.velocityMPS * (1 - alpha) + measuredVelocity * alpha
        }
        var updated = track
        updated.courtPositionM = candidate.courtPositionM
        updated.lastMeasuredPositionM = candidate.courtPositionM
        updated.velocityMPS = velocity
        updated.footpointPx = candidate.detection.footpoint
        updated.pixelRect = candidate.detection.pixelRect
        updated.confidence = candidate.detection.confidence
        updated.lastSeenTime = time
        updated.lastUpdateTime = time
        updated.missedTicks = 0
        updated.isCoasting = false
        updated.trailM = appendedTrail(track.trailM, candidate.courtPositionM)
        return updated
    }

    private func coast(_ track: TrackState, time: TimeInterval) -> TrackState {
        let dt = max(0, time - track.lastUpdateTime)
        let decay = exp(-dt / max(configuration.velocityDecayTau, 0.001))
        var updated = track
        updated.velocityMPS = track.velocityMPS * decay
        updated.lastUpdateTime = time
        updated.missedTicks += 1
        updated.isCoasting = true
        updated.trailM = appendedTrail(track.trailM, track.courtPositionM)
        return updated
    }

    private func appendedTrail(_ trail: [SIMD2<Double>], _ point: SIMD2<Double>) -> [SIMD2<Double>] {
        var updated = trail
        if updated.last.map({ simd_length($0 - point) > 0.03 }) ?? true {
            updated.append(point)
        }
        if updated.count > configuration.maxTrailPoints {
            updated.removeFirst(updated.count - configuration.maxTrailPoints)
        }
        return updated
    }

    private func snapshot(
        time: TimeInterval,
        homography: CourtHomography,
        calibrationQuality: CalibrationQuality,
        diagnostics: CourtTrackingDiagnostics
    ) -> CourtTrackingSnapshot {
        let players = CourtPlayerSlot.allCases.compactMap { slot -> CourtTrackedPlayer? in
            guard let track = tracks[slot] else { return nil }
            let t = SIMD2<Double>(
                Double(SquashCourtGeometry.tPointM.x),
                Double(SquashCourtGeometry.tPointM.y)
            )
            return CourtTrackedPlayer(
                slot: slot,
                courtPositionM: track.courtPositionM,
                footpointPx: track.footpointPx,
                pixelRect: track.pixelRect,
                confidence: track.confidence,
                isCoasting: track.isCoasting,
                missedTicks: track.missedTicks,
                trailM: track.trailM,
                tDistanceM: simd_length(track.courtPositionM - t)
            )
        }
        return CourtTrackingSnapshot(
            time: time,
            homography: homography,
            calibrationQuality: calibrationQuality,
            players: players,
            diagnostics: diagnostics
        )
    }
}
