import Foundation

/// Single source of truth for the app's JSON decoder/encoder configurations.
/// Each factory returns a freshly-configured instance (Swift 6 concurrency-safe —
/// no shared mutable state).
enum RallyIQJSONCodec {
    /// Rally session payloads: ISO-8601 dates.
    static func sessionDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }

    /// Rally session payloads: ISO-8601 dates, pretty-printed + sorted keys.
    static func sessionEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return encoder
    }
}

struct CourtPoint: Codable, Hashable {
    var x: Double
    var y: Double

    init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        x = try container.decode(Double.self)
        y = try container.decode(Double.self)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(x)
        try container.encode(y)
    }
}

/// Limits shared by manual calibration and the auto-calibration fit.
enum CalibrationData {
    static let landmarkNames = [
        "front_left",
        "front_right",
        "service_center_rear",
        "service_left_rear",
        "service_right_rear",
        "short_left_outer",
        "short_left_wall",
        "short_right_outer",
        "short_right_wall",
        "t_point"
    ]
    static let minimumVisibleLandmarks = 8
    static let minimumDegradedVisibleLandmarks = 4
    static let maximumSkippedLandmarks = 2
    static let maximumReprojectionErrorPx = 80.0
}

/// On-device court review, persisted per session as its own JSON file: an instant, offline
/// record of the live court coach for the take.
struct CourtReviewReport: Codable, Equatable, Sendable {
    var recordedAt: Date
    var durationSeconds: Double
    var players: [CourtReviewPlayer]
    var cues: [CourtReviewCue]
    var findings: [Finding] = []

    /// Builds a report from a capture's final mobility snapshot + accumulated cue log.
    /// Returns nil for an empty take (no players AND no cues) so callers skip persisting
    /// a useless report. Player display names come from the calibration draft.
    static func make(
        recordedAt: Date,
        durationSeconds: Double,
        mobility: CourtMobilitySnapshot,
        cues: [CourtReviewCue],
        player1DisplayName: String,
        player2DisplayName: String
    ) -> CourtReviewReport? {
        let players = mobility.players.map { player in
            CourtReviewPlayer(
                slot: player.slot,
                displayName: player.slot == .player1 ? player1DisplayName : player2DisplayName,
                distanceM: player.distanceM,
                tControlShare: player.tControlShare,
                averageReturnToTSeconds: player.averageReturnToTSeconds,
                returnToTCount: player.returnToTCount
            )
        }
        guard !players.isEmpty || !cues.isEmpty else { return nil }
        return CourtReviewReport(
            recordedAt: recordedAt,
            durationSeconds: durationSeconds,
            players: players,
            cues: cues
        )
    }
}

extension CourtReviewReport {
    private enum CodingKeys: String, CodingKey {
        case recordedAt, durationSeconds, players, cues
        case findings = "faults"  // saved reports already use this key
    }

    /// Tolerates persisted JSON written before Findings existed (no "faults" key) —
    /// the synthesized Decodable would throw keyNotFound; this defaults it to [].
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        recordedAt = try c.decode(Date.self, forKey: .recordedAt)
        durationSeconds = try c.decode(Double.self, forKey: .durationSeconds)
        players = try c.decode([CourtReviewPlayer].self, forKey: .players)
        cues = try c.decode([CourtReviewCue].self, forKey: .cues)
        findings = try c.decodeIfPresent([Finding].self, forKey: .findings) ?? []
    }

    func withFindings(_ findings: [Finding]) -> CourtReviewReport {
        var copy = self; copy.findings = findings; return copy
    }
}

extension CourtReviewReport {
    /// One-line summary for the session-detail teaser, e.g. "0:47 · 12.3m · T 41% · 3 cues".
    var teaser: String {
        let d = Int(durationSeconds.rounded())
        let clock = "\(d / 60):\(String(format: "%02d", d % 60))"
        var parts = [clock]
        if let p = players.first {
            parts.append(String(format: "%.1fm", p.distanceM))
            parts.append(String(format: "T %.0f%%", p.tControlShare * 100))
        }
        parts.append("\(cues.count) cue\(cues.count == 1 ? "" : "s")")
        return parts.joined(separator: " · ")
    }
}

struct CourtReviewPlayer: Codable, Equatable, Sendable {
    var slot: CourtPlayerSlot
    var displayName: String
    var distanceM: Double
    var tControlShare: Double
    var averageReturnToTSeconds: TimeInterval?
    var returnToTCount: Int
}

struct CourtReviewCue: Codable, Equatable, Sendable {
    var videoTimeSeconds: TimeInterval
    var spokenText: String
    var conceptID: String?
    var focusArea: String?
    var isReinforcing: Bool?
}
