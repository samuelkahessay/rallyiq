import CoreGraphics
import Foundation
import simd

enum CourtPlayerSlot: String, Codable, CaseIterable, Identifiable, Sendable {
    case player1
    case player2

    var id: String { rawValue }

    var label: String {
        switch self {
        case .player1: return "P1"
        case .player2: return "P2"
        }
    }
}

struct CourtTrackedPlayer: Identifiable, Equatable, Sendable {
    var slot: CourtPlayerSlot
    var courtPositionM: SIMD2<Double>
    var footpointPx: CourtPoint
    var pixelRect: CGRect
    var confidence: Double
    var isCoasting: Bool
    var missedTicks: Int
    var trailM: [SIMD2<Double>]
    var tDistanceM: Double

    var id: String { slot.id }
    var label: String { slot.label }
}

struct CourtTrackingDiagnostics: Equatable, Sendable {
    var identityUncertain: Bool = false
    var swapRiskCount: Int = 0
    var validDetectionCount: Int = 0
    var rejectedDetectionCount: Int = 0
}

struct CourtTrackingSnapshot: Equatable, Sendable {
    var time: TimeInterval
    var homography: CourtHomography
    var calibrationQuality: CalibrationQuality
    var players: [CourtTrackedPlayer]
    var diagnostics: CourtTrackingDiagnostics
}
